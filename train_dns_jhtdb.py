"""
Train / evaluate RAFT-PRNet on DNS/JHTDB style dense-flow datasets.

Folder layout per split:
    split_root/
      images_1/   frame t images
      images_2/   frame t+1 images
      flow/       .flo, .npy, or .npz flow labels, shape [H,W,2] or [2,H,W]
      valid/      optional masks, image/.npy/.npz, shape [H,W] or [1,H,W]

Main outputs:
    checkpoints/best.pth, checkpoints/latest.pth
    history.csv, best_val_metrics.json, test_metrics.json
    plots/loss_total.png, plots/epe_stages.png, plots/physics_metrics.png,
    plots/confidence_metrics.png, plots/error_histogram.png
    qualitative/*.png full performance panels

Ablation configs:
    raft_only, raft_conf, raft_phy, raft_sub,
    raft_conf_phy, raft_conf_sub, raft_phy_sub, raft_prnet_full
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from PIL import Image
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

from raft_prnet_model import (
    LossConfig,
    OfficialRAFTConfig,
    PRNetConfig,
    RAFTPRLoss,
    RAFTPRNet,
    build_model,
)

TAG_FLOAT = 202021.25


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_flo(path: Path) -> np.ndarray:
    with open(path, "rb") as f:
        tag = np.fromfile(f, np.float32, count=1)
        if len(tag) != 1 or float(tag[0]) != TAG_FLOAT:
            raise ValueError(f"Invalid .flo tag in {path}")
        w = int(np.fromfile(f, np.int32, count=1)[0])
        h = int(np.fromfile(f, np.int32, count=1)[0])
        data = np.fromfile(f, np.float32, count=2 * w * h)
    if data.size != 2 * w * h:
        raise ValueError(f"Unexpected .flo payload size in {path}")
    return data.reshape(h, w, 2).astype(np.float32)


def _load_flow_array(path: Path) -> np.ndarray:
    suf = path.suffix.lower()
    if suf == ".flo":
        flow = read_flo(path)
    elif suf == ".npy":
        flow = np.load(path)
    elif suf == ".npz":
        z = np.load(path)
        if "flow" in z:
            flow = z["flow"]
        elif {"u", "v"}.issubset(set(z.files)):
            flow = np.stack([z["u"], z["v"]], axis=-1)
        else:
            raise ValueError(f"Unsupported .npz flow keys in {path}: {z.files}")
    else:
        raise ValueError(f"Unsupported flow file {path}")
    if flow.ndim == 3 and flow.shape[0] == 2:
        flow = np.transpose(flow, (1, 2, 0))
    if flow.ndim != 3 or flow.shape[-1] != 2:
        raise ValueError(f"Unsupported flow shape {flow.shape} in {path}")
    return flow.astype(np.float32)


def _load_valid_array(path: Optional[Path], shape_hw: Tuple[int, int]) -> np.ndarray:
    h, w = shape_hw
    if path is None or not path.exists():
        return np.ones((h, w), dtype=np.float32)
    suf = path.suffix.lower()
    if suf in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}:
        arr = np.asarray(Image.open(path).convert("L")).astype(np.float32) / 255.0
    elif suf == ".npy":
        arr = np.load(path).astype(np.float32)
    elif suf == ".npz":
        z = np.load(path)
        key = "valid" if "valid" in z else z.files[0]
        arr = z[key].astype(np.float32)
    else:
        return np.ones((h, w), dtype=np.float32)
    if arr.ndim == 3:
        arr = arr.squeeze()
    arr = (arr > 0.5).astype(np.float32)
    return arr


class FlowFolderDataset(Dataset):
    def __init__(self, root: str, image_size: Tuple[int, int] = (384, 512)):
        self.root = Path(root)
        self.image_size = image_size
        self.img1_files = sorted([p for p in (self.root / "images_1").glob("*") if p.is_file()])
        self.img2_files = sorted([p for p in (self.root / "images_2").glob("*") if p.is_file()])
        flow_files: List[Path] = []
        for ext in ("*.flo", "*.npy", "*.npz"):
            flow_files.extend(sorted((self.root / "flow").glob(ext)))
        self.flow_files = sorted(flow_files)
        valid_dir = self.root / "valid"
        self.valid_files: Dict[str, Path] = {}
        if valid_dir.exists():
            for p in valid_dir.glob("*"):
                self.valid_files[p.stem] = p
        n = min(len(self.img1_files), len(self.img2_files), len(self.flow_files))
        self.img1_files, self.img2_files, self.flow_files = self.img1_files[:n], self.img2_files[:n], self.flow_files[:n]
        if n == 0:
            raise RuntimeError(f"No samples found in {root}. Expected images_1/images_2/flow.")

    def __len__(self):
        return len(self.flow_files)

    def _load_image(self, path: Path) -> torch.Tensor:
        img = Image.open(path).convert("RGB").resize(self.image_size[::-1], Image.BILINEAR)
        arr = np.asarray(img).astype(np.float32)
        return torch.from_numpy(arr).permute(2, 0, 1)

    def _load_flow(self, path: Path) -> torch.Tensor:
        flow = _load_flow_array(path)
        h0, w0 = flow.shape[:2]
        h1, w1 = self.image_size
        ft = torch.from_numpy(flow).permute(2, 0, 1).float()
        ft = F.interpolate(ft[None], size=(h1, w1), mode="bilinear", align_corners=True)[0]
        ft[0] *= float(w1) / float(w0)
        ft[1] *= float(h1) / float(h0)
        return ft

    def _load_valid(self, flow_path: Path, flow_shape: Tuple[int, int]) -> torch.Tensor:
        path = self.valid_files.get(flow_path.stem, None)
        arr = _load_valid_array(path, flow_shape)
        h1, w1 = self.image_size
        vt = torch.from_numpy(arr)[None, None].float()
        vt = F.interpolate(vt, size=(h1, w1), mode="nearest")[0]
        return vt

    def __getitem__(self, idx):
        flow_np = _load_flow_array(self.flow_files[idx])
        return {
            "image1": self._load_image(self.img1_files[idx]),
            "image2": self._load_image(self.img2_files[idx]),
            "flow_gt": self._load_flow(self.flow_files[idx]),
            "valid": self._load_valid(self.flow_files[idx], flow_np.shape[:2]),
            "name": self.flow_files[idx].stem,
        }


# -----------------------------------------------------------------------------
# Metrics / visualization
# -----------------------------------------------------------------------------


def divergence_np(flow: np.ndarray) -> np.ndarray:
    return np.gradient(flow[..., 0], axis=1) + np.gradient(flow[..., 1], axis=0)


def curl_np(flow: np.ndarray) -> np.ndarray:
    return np.gradient(flow[..., 1], axis=1) - np.gradient(flow[..., 0], axis=0)


def flow_to_rgb(flow: np.ndarray, clip_mag: Optional[float] = None) -> np.ndarray:
    fx, fy = flow[..., 0], flow[..., 1]
    mag = np.sqrt(fx * fx + fy * fy)
    ang = np.arctan2(fy, fx)
    hue = (ang + np.pi) / (2 * np.pi)
    if clip_mag is None:
        clip_mag = max(float(np.percentile(mag, 99)), 1e-6)
    sat = np.clip(mag / clip_mag, 0, 1)
    val = np.ones_like(sat)
    import colorsys
    rgb = np.empty((*flow.shape[:2], 3), dtype=np.float32)
    for i in range(flow.shape[0]):
        for j in range(flow.shape[1]):
            rgb[i, j] = colorsys.hsv_to_rgb(float(hue[i, j]), float(sat[i, j]), float(val[i, j]))
    return (rgb * 255).astype(np.uint8)


def spectrum1d(field2d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    field = field2d - np.nanmean(field2d)
    field = np.nan_to_num(field)
    p2 = np.abs(np.fft.fft2(field)) ** 2
    h, w = field.shape
    ky = np.fft.fftfreq(h) * h
    kx = np.fft.fftfreq(w) * w
    yy, xx = np.meshgrid(ky, kx, indexing="ij")
    kr = np.sqrt(xx * xx + yy * yy).astype(np.int32)
    kmax = int(kr.max()) + 1
    spec = np.bincount(kr.ravel(), weights=p2.ravel(), minlength=kmax)
    cnt = np.bincount(kr.ravel(), minlength=kmax)
    return np.arange(kmax), spec / np.maximum(cnt, 1)


class StageMetric:
    def __init__(self):
        self.count = 0
        self.epe_sum = 0.0
        self.sqe_sum = 0.0
        self.acc1_sum = 0.0
        self.acc3_sum = 0.0
        self.acc5_sum = 0.0
        self.mae_u_sum = 0.0
        self.mae_v_sum = 0.0
        self.div_sum = 0.0
        self.vort_sum = 0.0

    def update(self, pred: torch.Tensor, gt: torch.Tensor, valid: torch.Tensor) -> None:
        pred_np = pred.detach().cpu().numpy()
        gt_np = gt.detach().cpu().numpy()
        valid_np = (valid.detach().cpu().numpy()[:, 0] > 0.5)
        diff = pred - gt
        epe = torch.linalg.norm(diff, dim=1)
        valid_bool = valid[:, 0] > 0.5
        if valid_bool.any():
            e = epe[valid_bool]
            du = diff[:, 0].abs()[valid_bool]
            dv = diff[:, 1].abs()[valid_bool]
            self.count += int(e.numel())
            self.epe_sum += float(e.sum().item())
            self.sqe_sum += float((e * e).sum().item())
            self.acc1_sum += float((e < 1.0).sum().item())
            self.acc3_sum += float((e < 3.0).sum().item())
            self.acc5_sum += float((e < 5.0).sum().item())
            self.mae_u_sum += float(du.sum().item())
            self.mae_v_sum += float(dv.sum().item())
            for b in range(pred.shape[0]):
                p = np.transpose(pred_np[b], (1, 2, 0))
                g = np.transpose(gt_np[b], (1, 2, 0))
                m = valid_np[b]
                self.div_sum += float(np.abs(divergence_np(p) - divergence_np(g))[m].sum())
                self.vort_sum += float(np.abs(curl_np(p) - curl_np(g))[m].sum())

    def compute(self, prefix: str) -> Dict[str, float]:
        n = max(self.count, 1)
        return {
            f"{prefix}_epe": self.epe_sum / n,
            f"{prefix}_rmse": math.sqrt(self.sqe_sum / n),
            f"{prefix}_acc1": self.acc1_sum / n,
            f"{prefix}_acc3": self.acc3_sum / n,
            f"{prefix}_acc5": self.acc5_sum / n,
            f"{prefix}_mae_u": self.mae_u_sum / n,
            f"{prefix}_mae_v": self.mae_v_sum / n,
            f"{prefix}_div_mae": self.div_sum / n,
            f"{prefix}_vort_mae": self.vort_sum / n,
        }


def confidence_stats(conf: np.ndarray, epe: np.ndarray, valid: np.ndarray, thr: float = 1.0, bins: int = 10) -> Dict[str, float]:
    conf = conf[valid]
    epe = epe[valid]
    if conf.size == 0:
        return {"conf_ece": math.nan, "conf_epe_corr": math.nan}
    success = (epe < thr).astype(np.float32)
    ece = 0.0
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        idx = ((conf >= lo) & (conf < hi)) if i < bins - 1 else ((conf >= lo) & (conf <= hi))
        if idx.any():
            ece += float(idx.mean()) * abs(float(success[idx].mean()) - float(conf[idx].mean()))
    corr = float(np.corrcoef(conf.astype(np.float32), -epe.astype(np.float32))[0, 1]) if conf.size > 1 else math.nan
    return {"conf_ece": ece, "conf_epe_corr": corr}


def save_panel(batch: Dict, out: Dict[str, torch.Tensor], out_path: Path, idx: int = 0) -> None:
    image = batch["image1"][idx].detach().cpu().numpy().transpose(1, 2, 0).clip(0, 255).astype(np.uint8)
    gt = batch["flow_gt"][idx].detach().cpu().numpy().transpose(1, 2, 0)
    valid = (batch["valid"][idx, 0].detach().cpu().numpy() > 0.5)
    raft = out["flow_raft"][idx].detach().cpu().numpy().transpose(1, 2, 0)
    phy = out["flow_phy"][idx].detach().cpu().numpy().transpose(1, 2, 0)
    final = out["flow_final"][idx].detach().cpu().numpy().transpose(1, 2, 0)
    conf = out["conf_post"][idx, 0].detach().cpu().numpy()
    clip = max(np.percentile(np.linalg.norm(gt, axis=-1), 99), 1e-6)
    epe_r = np.linalg.norm(raft - gt, axis=-1)
    epe_p = np.linalg.norm(phy - gt, axis=-1)
    epe_f = np.linalg.norm(final - gt, axis=-1)
    div_err = np.abs(divergence_np(final) - divergence_np(gt))
    vort_err = np.abs(curl_np(final) - curl_np(gt))

    fig, ax = plt.subplots(3, 4, figsize=(17, 12))
    ax = ax.ravel()
    items = [
        (image, "Image1", None),
        (flow_to_rgb(gt, clip), "GT Flow", None),
        (flow_to_rgb(raft, clip), "RAFT Flow", None),
        (flow_to_rgb(final, clip), "Final Flow", None),
        (np.where(valid, epe_r, np.nan), f"RAFT EPE mean={np.nanmean(np.where(valid,epe_r,np.nan)):.3f}", "magma"),
        (np.where(valid, epe_p, np.nan), f"Physics EPE mean={np.nanmean(np.where(valid,epe_p,np.nan)):.3f}", "magma"),
        (np.where(valid, epe_f, np.nan), f"Final EPE mean={np.nanmean(np.where(valid,epe_f,np.nan)):.3f}", "magma"),
        (np.where(valid, conf, np.nan), "Posterior Confidence", "viridis"),
        (np.where(valid, div_err, np.nan), "Divergence Error", "coolwarm"),
        (np.where(valid, vort_err, np.nan), "Vorticity Error", "coolwarm"),
    ]
    for i, (im, title, cmap) in enumerate(items):
        show = ax[i].imshow(im, cmap=cmap)
        ax[i].set_title(title)
        ax[i].axis("off")
        if cmap is not None:
            fig.colorbar(show, ax=ax[i], fraction=0.046, pad=0.04)
    k_gt, s_gt = spectrum1d(np.linalg.norm(gt, axis=-1))
    k_pr, s_pr = spectrum1d(np.linalg.norm(final, axis=-1))
    ax[10].plot(k_gt[1:80], s_gt[1:80], label="GT")
    ax[10].plot(k_pr[1:80], s_pr[1:80], label="Final")
    ax[10].set_title("1D Energy Spectrum")
    ax[10].legend()
    ax[10].grid(alpha=0.3)
    ax[11].hist(epe_f[valid].ravel(), bins=60)
    ax[11].set_title("Final EPE Histogram")
    ax[11].grid(alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close(fig)


def save_history(rows: List[Dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def plot(keys: List[str], name: str, title: str):
        plt.figure(figsize=(8, 5))
        xs = [r["epoch"] for r in rows]
        for k in keys:
            if k in rows[0]:
                plt.plot(xs, [r.get(k, math.nan) for r in rows], label=k)
        plt.title(title)
        plt.xlabel("Epoch")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        (out_dir / "plots").mkdir(exist_ok=True)
        plt.savefig(out_dir / "plots" / name, dpi=160)
        plt.close()

    plot(["train_loss_total", "val_loss_total"], "loss_total.png", "Total Loss")
    plot(["val_flow_raft_epe", "val_flow_phy_epe", "val_flow_final_epe"], "epe_stages.png", "Stage EPE")
    plot(["val_flow_final_div_mae", "val_flow_final_vort_mae"], "physics_metrics.png", "Physics Metrics")
    plot(["val_conf_ece", "val_conf_epe_corr"], "confidence_metrics.png", "Confidence Metrics")


# -----------------------------------------------------------------------------
# Train / validate
# -----------------------------------------------------------------------------


ABLATIONS = {
    "raft_only": dict(conf=False, phy=False, sub=False),
    "raft_conf": dict(conf=True, phy=False, sub=False),
    "raft_phy": dict(conf=False, phy=True, sub=False),
    "raft_sub": dict(conf=False, phy=False, sub=True),
    "raft_conf_phy": dict(conf=True, phy=True, sub=False),
    "raft_conf_sub": dict(conf=True, phy=False, sub=True),
    "raft_phy_sub": dict(conf=False, phy=True, sub=True),
    "raft_prnet_full": dict(conf=True, phy=True, sub=True),
}


@dataclass
class TrainConfig:
    config: str = "raft_prnet_full"
    train_root: Optional[str] = None
    val_root: Optional[str] = None
    test_root: Optional[str] = None
    raft_repo: Optional[str] = None
    raft_ckpt: Optional[str] = None
    output_dir: str = "./runs_raft_prnet"
    img_h: int = 384
    img_w: int = 512
    batch_size: int = 2
    workers: int = 2
    epochs: int = 30
    lr: float = 1e-4
    weight_decay: float = 1e-5
    raft_iters: int = 12
    freeze_backbone: bool = False
    device: str = "cuda"
    amp: bool = True
    seed: int = 42
    log_interval: int = 20
    max_visualizations: int = 8
    eval_only: bool = False
    resume: Optional[str] = None
    allow_dummy_backbone: bool = False
    w_div: float = 0.0


def build_cfg(args: TrainConfig) -> PRNetConfig:
    ab = ABLATIONS[args.config]
    return PRNetConfig(
        raft=OfficialRAFTConfig(
            repo_path=args.raft_repo,
            checkpoint_path=args.raft_ckpt,
            allow_dummy_backbone=args.allow_dummy_backbone,
        ),
        use_posterior_confidence=ab["conf"],
        use_physics_refiner=ab["phy"],
        use_subpixel_refiner=ab["sub"],
        use_pressure_aux=ab["phy"],
    )


def make_loader(root: Optional[str], cfg: TrainConfig, shuffle: bool) -> Optional[DataLoader]:
    if root is None:
        return None
    ds = FlowFolderDataset(root, image_size=(cfg.img_h, cfg.img_w))
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle, num_workers=cfg.workers, pin_memory=True, drop_last=False)


class RunningAvg:
    def __init__(self):
        self.sums: Dict[str, float] = {}
        self.n = 0

    def update(self, d: Dict[str, float], n: int):
        for k, v in d.items():
            self.sums[k] = self.sums.get(k, 0.0) + float(v) * n
        self.n += n

    def compute(self):
        return {k: v / max(self.n, 1) for k, v in self.sums.items()}


def train_one_epoch(model: RAFTPRNet, loader: DataLoader, opt, sched, scaler, loss_fn, cfg: TrainConfig, epoch: int) -> Dict[str, float]:
    model.train()
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    meter = RunningAvg()
    use_amp = cfg.amp and device.type == "cuda"
    for bi, batch in enumerate(loader):
        image1, image2 = batch["image1"].to(device), batch["image2"].to(device)
        flow_gt, valid = batch["flow_gt"].to(device), batch["valid"].to(device)
        opt.zero_grad(set_to_none=True)
        with autocast(enabled=use_amp):
            out = model(image1, image2, iters=cfg.raft_iters)
            loss, br = loss_fn(out, flow_gt, valid)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if sched is not None:
            sched.step()
        meter.update(br, image1.size(0))
        if (bi + 1) % cfg.log_interval == 0:
            print(f"[E{epoch+1} {bi+1}/{len(loader)}] loss={br['loss_total']:.4f} final={br['loss_final']:.4f} lr={opt.param_groups[0]['lr']:.2e}")
    return meter.compute()


@torch.no_grad()
def validate(model: RAFTPRNet, loader: DataLoader, loss_fn, cfg: TrainConfig, epoch: int, save_visuals: bool = False) -> Dict[str, float]:
    model.eval()
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    loss_meter = RunningAvg()
    stages = {"flow_raft": StageMetric(), "flow_phy": StageMetric(), "flow_final": StageMetric()}
    conf_all, epe_all, valid_all = [], [], []
    t_sum, n_img, vis_count = 0.0, 0, 0
    out_dir = Path(cfg.output_dir)
    for batch in loader:
        image1, image2 = batch["image1"].to(device), batch["image2"].to(device)
        flow_gt, valid = batch["flow_gt"].to(device), batch["valid"].to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.time()
        out = model(image1, image2, iters=cfg.raft_iters)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_sum += time.time() - t0
        _, br = loss_fn(out, flow_gt, valid)
        loss_meter.update(br, image1.size(0))
        for k, sm in stages.items():
            sm.update(out[k], flow_gt, valid)
        epe = torch.linalg.norm(out["flow_final"] - flow_gt, dim=1).detach().cpu().numpy()
        conf_all.append(out["conf_post"][:, 0].detach().cpu().numpy())
        epe_all.append(epe)
        valid_all.append((valid[:, 0].detach().cpu().numpy() > 0.5))
        if save_visuals and vis_count < cfg.max_visualizations:
            for b in range(min(image1.size(0), cfg.max_visualizations - vis_count)):
                name = batch.get("name", [f"sample_{vis_count}"])[b]
                save_panel(batch, out, out_dir / "qualitative" / f"epoch{epoch+1:03d}_{name}.png", idx=b)
                vis_count += 1
        n_img += image1.size(0)
    metrics = loss_meter.compute()
    for k, sm in stages.items():
        metrics.update(sm.compute(k))
    metrics.update(confidence_stats(np.concatenate(conf_all), np.concatenate(epe_all), np.concatenate(valid_all)))
    metrics["ms_per_image"] = 1000.0 * t_sum / max(n_img, 1)
    return metrics


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def save_ckpt(model, opt, scaler, epoch, cfg, model_cfg, best, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": opt.state_dict() if opt is not None else None,
        "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
        "best_metric": best,
        "train_config": asdict(cfg),
        "model_config": asdict(model_cfg),
    }, path)


def maybe_resume(model, opt, scaler, path: Optional[str]):
    if not path:
        return 0, float("inf")
    ckpt = torch.load(path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if opt is not None and ckpt.get("optimizer_state_dict") is not None:
        opt.load_state_dict(ckpt["optimizer_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return int(ckpt.get("epoch", 0)), float(ckpt.get("best_metric", float("inf")))


def run(cfg: TrainConfig) -> None:
    if cfg.img_h % 8 != 0 or cfg.img_w % 8 != 0 or min(cfg.img_h, cfg.img_w) < 64:
        raise ValueError("img_h/img_w must be >=64 and divisible by 8.")
    if cfg.freeze_backbone and cfg.config == "raft_only":
        raise ValueError("raft_only + freeze_backbone has no trainable parameters.")
    set_seed(cfg.seed)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json(asdict(cfg), out_dir / "run_config.json")
    model_cfg = build_cfg(cfg)
    save_json(asdict(model_cfg), out_dir / "model_config.json")
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    model = build_model(model_cfg).to(device)
    if cfg.freeze_backbone:
        model.freeze_raft_backbone()
        print("[Info] RAFT backbone frozen; training posterior modules only.")

    train_loader = make_loader(cfg.train_root, cfg, True)
    val_loader = make_loader(cfg.val_root, cfg, False)
    test_loader = make_loader(cfg.test_root, cfg, False)
    if val_loader is None:
        raise ValueError("--val_root is required.")
    params = [p for p in model.parameters() if p.requires_grad]
    if not params:
        raise RuntimeError("No trainable parameters. Check config/freeze_backbone.")
    opt = optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = max(1, (len(train_loader) if train_loader is not None else 1) * max(cfg.epochs, 1))
    sched = optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=steps, pct_start=0.05) if train_loader is not None and not cfg.eval_only else None
    scaler = GradScaler(enabled=cfg.amp and device.type == "cuda")
    loss_fn = RAFTPRLoss(LossConfig(w_div=cfg.w_div)).to(device)
    start_epoch, best = maybe_resume(model, opt, scaler, cfg.resume)

    if cfg.eval_only:
        metrics = validate(model, val_loader, loss_fn, cfg, start_epoch, save_visuals=True)
        save_json(metrics, out_dir / "eval_metrics.json")
        print(json.dumps(metrics, indent=2))
        return

    if train_loader is None:
        raise ValueError("--train_root is required unless --eval_only is used.")
    history: List[Dict] = []
    for epoch in range(start_epoch, cfg.epochs):
        tr = train_one_epoch(model, train_loader, opt, sched, scaler, loss_fn, cfg, epoch)
        va = validate(model, val_loader, loss_fn, cfg, epoch, save_visuals=False)
        row = {"epoch": epoch + 1}
        row.update({f"train_{k}": v for k, v in tr.items()})
        row.update({f"val_{k}": v for k, v in va.items()})
        history.append(row)
        save_history(history, out_dir)
        print(f"[Val] raft={va['flow_raft_epe']:.4f} phy={va['flow_phy_epe']:.4f} final={va['flow_final_epe']:.4f} div={va['flow_final_div_mae']:.4f} vort={va['flow_final_vort_mae']:.4f} confECE={va['conf_ece']:.4f}")
        save_ckpt(model, opt, scaler, epoch + 1, cfg, model_cfg, best, out_dir / "checkpoints" / "latest.pth")
        if va["flow_final_epe"] < best:
            best = va["flow_final_epe"]
            save_ckpt(model, opt, scaler, epoch + 1, cfg, model_cfg, best, out_dir / "checkpoints" / "best.pth")
            save_json(va, out_dir / "best_val_metrics.json")
            _ = validate(model, val_loader, loss_fn, cfg, epoch, save_visuals=True)
    if test_loader is not None:
        ckpt = torch.load(out_dir / "checkpoints" / "best.pth", map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"], strict=False)
        te = validate(model, test_loader, loss_fn, cfg, cfg.epochs, save_visuals=True)
        save_json(te, out_dir / "test_metrics.json")
        print("[Test]", json.dumps(te, indent=2))


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser()
    p.add_argument("--config", choices=list(ABLATIONS.keys()), default="raft_prnet_full")
    p.add_argument("--train_root", type=str, default=None)
    p.add_argument("--val_root", type=str, required=True)
    p.add_argument("--test_root", type=str, default=None)
    p.add_argument("--raft_repo", type=str, required=True)
    p.add_argument("--raft_ckpt", type=str, default=None)
    p.add_argument("--output_dir", type=str, default="./runs_raft_prnet")
    p.add_argument("--img_h", type=int, default=384)
    p.add_argument("--img_w", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-5)
    p.add_argument("--raft_iters", type=int, default=12)
    p.add_argument("--freeze_backbone", action="store_true")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--no_amp", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log_interval", type=int, default=20)
    p.add_argument("--max_visualizations", type=int, default=8)
    p.add_argument("--eval_only", action="store_true")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--allow_dummy_backbone", action="store_true")
    p.add_argument("--w_div", type=float, default=0.0)
    a = p.parse_args()
    return TrainConfig(
        config=a.config, train_root=a.train_root, val_root=a.val_root, test_root=a.test_root,
        raft_repo=a.raft_repo, raft_ckpt=a.raft_ckpt, output_dir=a.output_dir, img_h=a.img_h, img_w=a.img_w,
        batch_size=a.batch_size, workers=a.workers, epochs=a.epochs, lr=a.lr, weight_decay=a.weight_decay,
        raft_iters=a.raft_iters, freeze_backbone=a.freeze_backbone, device=a.device, amp=not a.no_amp,
        seed=a.seed, log_interval=a.log_interval, max_visualizations=a.max_visualizations,
        eval_only=a.eval_only, resume=a.resume, allow_dummy_backbone=a.allow_dummy_backbone, w_div=a.w_div,
    )


if __name__ == "__main__":
    run(parse_args())
