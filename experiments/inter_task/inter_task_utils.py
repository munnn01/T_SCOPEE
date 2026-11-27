#!/usr/bin/env python3
"""
Shared utilities for T-SCOPE Inter-Task Transfer Experiments (Table IV & Fig. 7d-i):
  - 100% real Bellard libbpg (`bpgenc` / `bpgdec`, x265, 4:2:0, 8-bit, m=8)
  - Exact 6.11M-param TemporalSCOPE loader & FP32 single-frame inference
  - Exact Bjontegaard Delta Rate (JCTVC-E137 PCHIP & VCEG-M33 cubic poly3) & BD-Metric
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.interpolate import PchipInterpolator


SHM_DIR = Path("/dev/shm/tscope_intertask_tmp")
_BPGDEC_SUPPORTS_PPM: Optional[bool] = None


def _ensure_tmp_dir() -> Path:
    base = SHM_DIR if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir()) / "tscope_intertask_tmp"
    base.mkdir(parents=True, exist_ok=True)
    return base


def detect_bpgdec_ppm_support() -> bool:
    """Probe once whether `bpgdec -o out.ppm` produces bit-exact output (faster than PNG)."""
    global _BPGDEC_SUPPORTS_PPM
    if _BPGDEC_SUPPORTS_PPM is not None:
        return _BPGDEC_SUPPORTS_PPM
    base = _ensure_tmp_dir()
    uid = uuid.uuid4().hex[:10]
    in_png = base / f"probe_{uid}.png"
    bpg_f = base / f"probe_{uid}.bpg"
    out_ppm = base / f"probe_{uid}.ppm"
    out_png = base / f"probe_{uid}_dec.png"
    try:
        arr = np.random.RandomState(42).randint(0, 256, (32, 32, 3), dtype=np.uint8)
        cv2.imwrite(str(in_png), arr, [int(cv2.IMWRITE_PNG_COMPRESSION), 0])
        subprocess.run(
            ["bpgenc", "-q", "34", "-m", "8", "-f", "420", "-b", "8", "-o", str(bpg_f), str(in_png)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        r1 = subprocess.run(["bpgdec", "-o", str(out_ppm), str(bpg_f)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        r2 = subprocess.run(["bpgdec", "-o", str(out_png), str(bpg_f)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if r1.returncode == 0 and r2.returncode == 0 and out_ppm.exists() and out_png.exists():
            d_ppm = cv2.imread(str(out_ppm), cv2.IMREAD_COLOR)
            d_png = cv2.imread(str(out_png), cv2.IMREAD_COLOR)
            _BPGDEC_SUPPORTS_PPM = (
                d_ppm is not None and d_png is not None and np.array_equal(d_ppm, d_png)
            )
        else:
            _BPGDEC_SUPPORTS_PPM = False
    except Exception:
        _BPGDEC_SUPPORTS_PPM = False
    finally:
        for p in (in_png, bpg_f, out_ppm, out_png):
            p.unlink(missing_ok=True)
    return _BPGDEC_SUPPORTS_PPM


def bpg_encode_decode_rgb(
    rgb_u8: np.ndarray,
    qp: int,
    m_level: int = 8,
    chroma: str = "420",
    bit_depth: int = 8,
) -> Tuple[np.ndarray, int]:
    """Encode & decode a single HxWx3 RGB uint8 image with real `bpgenc`/`bpgdec`."""
    use_ppm = detect_bpgdec_ppm_support()
    base = _ensure_tmp_dir()
    uid = uuid.uuid4().hex[:12]
    in_png = base / f"in_{uid}.png"
    bpg_f = base / f"cs_{uid}.bpg"
    out_img = base / (f"out_{uid}.ppm" if use_ppm else f"out_{uid}.png")
    try:
        bgr_in = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        ok = cv2.imwrite(str(in_png), bgr_in, [int(cv2.IMWRITE_PNG_COMPRESSION), 0])
        if not ok:
            raise RuntimeError(f"Failed writing temp PNG {in_png}")
        cmd_enc = [
            "bpgenc",
            "-q", str(int(qp)),
            "-m", str(int(m_level)),
            "-f", str(chroma),
            "-b", str(int(bit_depth)),
            "-o", str(bpg_f),
            str(in_png),
        ]
        subprocess.run(cmd_enc, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        n_bytes = int(bpg_f.stat().st_size)
        if n_bytes <= 0:
            raise RuntimeError(f"Empty BPG bitstream at qp={qp}")
        subprocess.run(
            ["bpgdec", "-o", str(out_img), str(bpg_f)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        bgr_out = cv2.imread(str(out_img), cv2.IMREAD_COLOR)
        if bgr_out is None:
            raise RuntimeError(f"Failed reading decoded BPG output {out_img}")
        rgb_out = cv2.cvtColor(bgr_out, cv2.COLOR_BGR2RGB)
        if rgb_out.shape != rgb_u8.shape:
            raise RuntimeError(f"BPG shape mismatch: {rgb_u8.shape} vs {rgb_out.shape}")
        return rgb_out, n_bytes
    finally:
        in_png.unlink(missing_ok=True)
        bpg_f.unlink(missing_ok=True)
        out_img.unlink(missing_ok=True)


def bpg_encode_decode_list(
    rgb_list: Sequence[np.ndarray],
    qp: int,
    m_level: int = 8,
    chroma: str = "420",
    bit_depth: int = 8,
    max_workers: Optional[int] = None,
) -> Tuple[List[np.ndarray], List[int]]:
    """Parallel real BPG encode+decode over a list of variable-size RGB uint8 images."""
    n = len(rgb_list)
    if n == 0:
        return [], []
    detect_bpgdec_ppm_support()
    workers = max_workers or max(2, min(n, os.cpu_count() or 8))

    def _job(img: np.ndarray) -> Tuple[np.ndarray, int]:
        return bpg_encode_decode_rgb(img, qp=qp, m_level=m_level, chroma=chroma, bit_depth=bit_depth)

    if workers <= 1 or n <= 1:
        res = [_job(im) for im in rgb_list]
    else:
        with ThreadPoolExecutor(max_workers=min(workers, n)) as ex:
            res = list(ex.map(_job, rgb_list))
    return [r[0] for r in res], [r[1] for r in res]


def bpg_encode_decode_array(
    imgs_u8: np.ndarray,
    qp: int,
    m_level: int = 8,
    chroma: str = "420",
    bit_depth: int = 8,
    max_workers: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Parallel real BPG encode+decode over fixed-shape [N, H, W, 3] RGB uint8 array."""
    n = len(imgs_u8)
    detect_bpgdec_ppm_support()
    workers = max_workers or max(2, min(n, os.cpu_count() or 8))
    out_imgs = np.empty_like(imgs_u8)
    out_bytes = np.empty((n,), dtype=np.int64)

    def _job(idx: int) -> Tuple[int, np.ndarray, int]:
        dec, nb = bpg_encode_decode_rgb(imgs_u8[idx], qp=qp, m_level=m_level, chroma=chroma, bit_depth=bit_depth)
        return idx, dec, nb

    if workers <= 1 or n <= 1:
        for i in range(n):
            _, dec, nb = _job(i)
            out_imgs[i] = dec
            out_bytes[i] = nb
    else:
        with ThreadPoolExecutor(max_workers=min(workers, n)) as ex:
            for idx, dec, nb in ex.map(_job, range(n)):
                out_imgs[idx] = dec
                out_bytes[idx] = nb
    return out_imgs, out_bytes


def qp_to_severity(qp: float) -> float:
    return float(min(1.0, max(0.0, (float(qp) - 22.0) / 25.0)))


def _import_temporal_scope():
    repo_root = Path(__file__).resolve().parent.parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        from src.tscope_model import TemporalSCOPE
        return TemporalSCOPE
    except ImportError:
        pass
    for candidate in ("/content/tscope_cls", "/content/tscope_det"):
        if os.path.isdir(candidate) and candidate not in sys.path:
            sys.path.insert(0, candidate)
    try:
        from temporal_scope import TemporalSCOPE
        return TemporalSCOPE
    except ImportError:
        from models.temporal_scope import TemporalSCOPE
        return TemporalSCOPE


def load_tscope_model(ckpt_path: str, device: torch.device) -> nn.Module:
    TemporalSCOPE = _import_temporal_scope()
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    num_fam = int(state["conditioner.family_emb.weight"].shape[0]) if "conditioner.family_emb.weight" in state else 2
    model = TemporalSCOPE(
        base_ch=48,
        num_families=num_fam,
        cond_dim=64,
        max_obj_res=0.025,
        max_bg_res=0.03,
        qg_size=16,
        max_delta_qp=4.0,
        keyframe_stride=32,
    ).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def tscope_preprocess_array_fp32(
    model: nn.Module,
    imgs_u8: np.ndarray,
    qp: float,
    device: torch.device,
    batch_size: int = 128,
    family_id: int = 0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Pure FP32+TF32 TemporalSCOPE preprocessing for fixed-shape [N, H, W, 3] arrays."""
    model.eval()
    n, h, w, _ = imgs_u8.shape
    pad_h = (16 - (h % 16)) % 16
    pad_w = (16 - (w % 16)) % 16
    out = np.empty_like(imgs_u8)
    sev_val = qp_to_severity(qp)

    attn_sum = 0.0
    mse_sum = 0.0
    gpu_time_s = 0.0

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        x = (
            torch.from_numpy(imgs_u8[start:end])
            .permute(0, 3, 1, 2)
            .to(device=device, dtype=torch.float32)
            / 255.0
        )
        x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else x
        bs = x.shape[0]
        fam = torch.full((bs,), family_id, dtype=torch.long, device=device)
        sev = torch.full((bs,), sev_val, dtype=torch.float32, device=device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = model(x_in, fam, sev, disable_temporal=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_time_s += time.perf_counter() - t0

        x_edit = res["i_edit"][:, :, :h, :w].clamp(0.0, 1.0)
        eff_attn = res["eff_attn_map"][:, :, :h, :w]
        attn_sum += float(eff_attn.mean().item()) * bs
        mse_sum += float(F.mse_loss(x_edit, x).item()) * bs
        out[start:end] = (x_edit.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)

    stats = {
        "mean_eff_attn": round(attn_sum / max(1, n), 5),
        "mean_edit_mse": round(mse_sum / max(1, n), 6),
        "preprocess_gpu_time_s": round(gpu_time_s, 4),
        "preprocess_ms_per_img": round((gpu_time_s * 1000.0) / max(1, n), 4),
        "severity": round(sev_val, 4),
        "family_id": int(family_id),
    }
    return out, stats


@torch.no_grad()
def tscope_preprocess_list_fp32(
    model: nn.Module,
    rgb_list: Sequence[np.ndarray],
    qp: float,
    device: torch.device,
    max_batch: int = 16,
    family_id: int = 0,
) -> Tuple[List[np.ndarray], Dict[str, float]]:
    """Pure FP32+TF32 TemporalSCOPE preprocessing for variable-resolution RGB uint8 images."""
    model.eval()
    n = len(rgb_list)
    if n == 0:
        return [], {}
    out_list: List[Optional[np.ndarray]] = [None] * n
    sev_val = qp_to_severity(qp)

    groups: Dict[Tuple[int, int], List[int]] = {}
    for idx, img in enumerate(rgb_list):
        h, w = img.shape[:2]
        groups.setdefault((h, w), []).append(idx)

    attn_sum = 0.0
    mse_sum = 0.0
    gpu_time_s = 0.0

    for (h, w), indices in groups.items():
        pad_h = (16 - (h % 16)) % 16
        pad_w = (16 - (w % 16)) % 16
        for start in range(0, len(indices), max_batch):
            sub_idx = indices[start : start + max_batch]
            bsz = len(sub_idx)
            batch_np = np.stack([rgb_list[i] for i in sub_idx], axis=0)
            x = (
                torch.from_numpy(batch_np)
                .to(device=device, dtype=torch.float32)
                .permute(0, 3, 1, 2)
                .contiguous()
                / 255.0
            )
            x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect") if (pad_h or pad_w) else x
            fam = torch.full((bsz,), int(family_id), device=device, dtype=torch.long)
            sev = torch.full((bsz,), float(sev_val), device=device, dtype=torch.float32)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            res = model(x_in, fam, sev, disable_temporal=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            gpu_time_s += time.perf_counter() - t0

            x_edit = res["i_edit"][:, :, :h, :w].float().clamp(0.0, 1.0)
            eff_attn = res["eff_attn_map"][:, :, :h, :w]
            attn_sum += float(eff_attn.mean().item()) * bsz
            mse_sum += float(F.mse_loss(x_edit, x).item()) * bsz
            edit_u8 = (x_edit.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            for k, orig_idx in enumerate(sub_idx):
                out_list[orig_idx] = edit_u8[k]

    stats = {
        "mean_eff_attn": round(attn_sum / max(1, n), 5),
        "mean_edit_mse": round(mse_sum / max(1, n), 6),
        "preprocess_gpu_time_s": round(gpu_time_s, 4),
        "preprocess_ms_per_img": round((gpu_time_s * 1000.0) / max(1, n), 4),
        "severity": round(sev_val, 4),
        "family_id": int(family_id),
    }
    return [im for im in out_list if im is not None], stats


def compute_psnr_list(orig_list: Sequence[np.ndarray], dec_list: Sequence[np.ndarray]) -> float:
    psnrs: List[float] = []
    for o, d in zip(orig_list, dec_list):
        diff = o.astype(np.float64) - d.astype(np.float64)
        mse = float(np.mean(diff * diff))
        psnrs.append(100.0 if mse <= 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse))
    return float(np.mean(psnrs)) if psnrs else 0.0


def pareto_monotone_curve(
    rate: Sequence[float],
    quality: Sequence[float],
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    r = np.asarray(rate, dtype=np.float64)
    q = np.asarray(quality, dtype=np.float64)
    valid = np.isfinite(r) & np.isfinite(q) & (r > 0)
    r, q = r[valid], q[valid]
    order = np.argsort(r)
    r, q = r[order], q[order]
    kept_r: List[float] = []
    kept_q: List[float] = []
    best_q = -math.inf
    for ri, qi in zip(r, q):
        if qi > best_q + eps:
            kept_r.append(float(ri))
            kept_q.append(float(qi))
            best_q = float(qi)
    return np.asarray(kept_r, dtype=np.float64), np.asarray(kept_q, dtype=np.float64)


def compute_bd_metrics(
    rate_anchor: Sequence[float],
    metric_anchor: Sequence[float],
    rate_test: Sequence[float],
    metric_test: Sequence[float],
    min_points: int = 3,
) -> Dict[str, Optional[float]]:
    """Exact BD-Rate (PCHIP & Poly3) + BD-Metric (PCHIP). Negative BD-Rate = saving."""
    r1, q1 = pareto_monotone_curve(rate_anchor, metric_anchor)
    r2, q2 = pareto_monotone_curve(rate_test, metric_test)
    out: Dict[str, Optional[float]] = {
        "bdbr_pchip_pct": None,
        "bdbr_poly3_pct": None,
        "bd_metric_pchip": None,
        "overlap_metric_lo": None,
        "overlap_metric_hi": None,
        "n_pts_anchor": int(len(r1)),
        "n_pts_test": int(len(r2)),
    }
    if len(r1) < min_points or len(r2) < min_points:
        return out
    lo_q = float(max(q1[0], q2[0]))
    hi_q = float(min(q1[-1], q2[-1]))
    if not (math.isfinite(lo_q) and math.isfinite(hi_q)) or hi_q <= lo_q + 1e-8:
        return out
    out["overlap_metric_lo"] = round(lo_q, 6)
    out["overlap_metric_hi"] = round(hi_q, 6)

    log_r1 = np.log(r1)
    log_r2 = np.log(r2)

    try:
        i1 = float(PchipInterpolator(q1, log_r1).integrate(lo_q, hi_q))
        i2 = float(PchipInterpolator(q2, log_r2).integrate(lo_q, hi_q))
        bdbr_pchip = (math.exp((i2 - i1) / (hi_q - lo_q)) - 1.0) * 100.0
        if math.isfinite(bdbr_pchip):
            out["bdbr_pchip_pct"] = round(float(bdbr_pchip), 2)
    except Exception:
        pass

    try:
        deg1 = min(3, len(q1) - 1)
        deg2 = min(3, len(q2) - 1)
        p1 = np.polyfit(q1, log_r1, deg1)
        p2 = np.polyfit(q2, log_r2, deg2)
        pi1 = np.polyint(p1)
        pi2 = np.polyint(p2)
        v1 = float(np.polyval(pi1, hi_q) - np.polyval(pi1, lo_q))
        v2 = float(np.polyval(pi2, hi_q) - np.polyval(pi2, lo_q))
        bdbr_poly3 = (math.exp((v2 - v1) / (hi_q - lo_q)) - 1.0) * 100.0
        if math.isfinite(bdbr_poly3):
            out["bdbr_poly3_pct"] = round(float(bdbr_poly3), 2)
    except Exception:
        pass

    try:
        lo_lr = float(max(log_r1[0], log_r2[0]))
        hi_lr = float(min(log_r1[-1], log_r2[-1]))
        if hi_lr > lo_lr + 1e-8:
            m1 = float(PchipInterpolator(log_r1, q1).integrate(lo_lr, hi_lr))
            m2 = float(PchipInterpolator(log_r2, q2).integrate(lo_lr, hi_lr))
            bd_m = (m2 - m1) / (hi_lr - lo_lr)
            if math.isfinite(bd_m):
                out["bd_metric_pchip"] = round(float(bd_m), 5)
    except Exception:
        pass

    return out
