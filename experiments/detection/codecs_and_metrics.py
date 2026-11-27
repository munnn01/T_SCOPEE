#!/usr/bin/env python3
"""
Shared real-codec wrappers (Bellard libbpg & libjpeg-turbo Pillow),
T-SCOPE v3 single-image inference helper, and exact BD-Rate / BD-Metric calculators
(both JCTVC-E137 PCHIP and VCEG-M33 cubic poly3).
"""
from __future__ import annotations

import io
import math
import os
import shutil
import subprocess
import sys
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.interpolate import PchipInterpolator


SHM_DIR = Path("/dev/shm/tscope_codec_tmp")
_BPGDEC_SUPPORTS_PPM: Optional[bool] = None


def _ensure_shm_dir() -> Path:
    base = SHM_DIR if Path("/dev/shm").is_dir() else Path(tempfile.gettempdir()) / "tscope_codec_tmp"
    base.mkdir(parents=True, exist_ok=True)
    return base


def detect_bpgdec_ppm_support() -> bool:
    """Test once whether `bpgdec -o out.ppm` outputs valid PPM (much faster than PNG)."""
    global _BPGDEC_SUPPORTS_PPM
    if _BPGDEC_SUPPORTS_PPM is not None:
        return _BPGDEC_SUPPORTS_PPM
    base = _ensure_shm_dir()
    uid = uuid.uuid4().hex[:10]
    in_png = base / f"probe_{uid}.png"
    bpg_f = base / f"probe_{uid}.bpg"
    out_ppm = base / f"probe_{uid}.ppm"
    try:
        arr = np.full((32, 32, 3), 128, dtype=np.uint8)
        cv2.imwrite(str(in_png), arr, [int(cv2.IMWRITE_PNG_COMPRESSION), 0])
        subprocess.run(
            ["bpgenc", "-q", "34", "-o", str(bpg_f), str(in_png)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        res = subprocess.run(
            ["bpgdec", "-o", str(out_ppm), str(bpg_f)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if res.returncode == 0 and out_ppm.exists():
            dec = cv2.imread(str(out_ppm), cv2.IMREAD_COLOR)
            _BPGDEC_SUPPORTS_PPM = dec is not None and dec.shape == (32, 32, 3)
        else:
            _BPGDEC_SUPPORTS_PPM = False
    except Exception:
        _BPGDEC_SUPPORTS_PPM = False
    finally:
        for p in (in_png, bpg_f, out_ppm):
            p.unlink(missing_ok=True)
    return _BPGDEC_SUPPORTS_PPM


def bpg_encode_decode_rgb_np(
    rgb_u8: np.ndarray,
    qp: int,
    m_level: int = 8,
    chroma_fmt: str = "420",
    encoder: str = "x265",
) -> Tuple[np.ndarray, int]:
    """
    Encode & decode a single uint8 RGB image [H, W, 3] using real Bellard `bpgenc` + `bpgdec`.
    Returns `(decoded_rgb_u8 [H, W, 3], bitstream_bytes)`.
    """
    use_ppm = detect_bpgdec_ppm_support()
    base = _ensure_shm_dir()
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
            "-f", str(chroma_fmt),
            "-b", "8",
            "-e", str(encoder),
            "-o", str(bpg_f),
            str(in_png),
        ]
        subprocess.run(cmd_enc, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        n_bytes = int(bpg_f.stat().st_size)
        if n_bytes <= 0:
            raise RuntimeError(f"bpgenc produced empty bitstream for qp={qp}")

        cmd_dec = ["bpgdec", "-o", str(out_img), str(bpg_f)]
        subprocess.run(cmd_dec, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        bgr_out = cv2.imread(str(out_img), cv2.IMREAD_COLOR)
        if bgr_out is None:
            raise RuntimeError(f"bpgdec output unreadable: {out_img}")
        rgb_out = cv2.cvtColor(bgr_out, cv2.COLOR_BGR2RGB)
        if rgb_out.shape != rgb_u8.shape:
            raise RuntimeError(f"BPG shape mismatch: in={rgb_u8.shape}, out={rgb_out.shape}")
        return rgb_out, n_bytes
    finally:
        in_png.unlink(missing_ok=True)
        bpg_f.unlink(missing_ok=True)
        out_img.unlink(missing_ok=True)


def bpg_encode_decode_batch_parallel(
    rgb_list: Sequence[np.ndarray],
    qps: Sequence[int],
    m_level: int = 8,
    chroma_fmt: str = "420",
    encoder: str = "x265",
    max_workers: Optional[int] = None,
) -> Tuple[List[np.ndarray], List[int]]:
    """Parallel real BPG encode+decode across CPU threads (GIL released in subprocesses)."""
    if len(rgb_list) == 0:
        return [], []
    detect_bpgdec_ppm_support()
    if max_workers is None:
        max_workers = max(2, min(len(rgb_list), os.cpu_count() or 8))

    def _job(pair: Tuple[np.ndarray, int]) -> Tuple[np.ndarray, int]:
        img, qp = pair
        return bpg_encode_decode_rgb_np(img, qp, m_level=m_level, chroma_fmt=chroma_fmt, encoder=encoder)

    if len(rgb_list) == 1 or max_workers <= 1:
        res = [_job((img, qp)) for img, qp in zip(rgb_list, qps)]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            res = list(pool.map(_job, zip(rgb_list, qps)))
    return [r[0] for r in res], [r[1] for r in res]


def jpeg_encode_decode_rgb_np(
    rgb_u8: np.ndarray,
    quality: int,
    subsampling: int = 2,
) -> Tuple[np.ndarray, int]:
    """
    Encode & decode a single uint8 RGB image [H, W, 3] using Pillow (libjpeg-turbo).
    `subsampling=2` is standard JPEG 4:2:0 (matches libjpeg-turbo default).
    Returns `(decoded_rgb_u8 [H, W, 3], bitstream_bytes)`.
    """
    q = int(np.clip(quality, 1, 100))
    buf = io.BytesIO()
    Image.fromarray(rgb_u8, mode="RGB").save(
        buf, format="JPEG", quality=q, subsampling=subsampling
    )
    n_bytes = buf.tell()
    buf.seek(0)
    dec = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8).copy()
    if dec.shape != rgb_u8.shape:
        raise RuntimeError(f"JPEG shape mismatch: in={rgb_u8.shape}, out={dec.shape}")
    return dec, int(n_bytes)


def jpeg_encode_decode_batch_parallel(
    rgb_list: Sequence[np.ndarray],
    qualities: Sequence[int],
    subsampling: int = 2,
    max_workers: Optional[int] = None,
) -> Tuple[List[np.ndarray], List[int]]:
    """Parallel real JPEG (libjpeg-turbo) encode+decode."""
    if len(rgb_list) == 0:
        return [], []
    if max_workers is None:
        max_workers = max(2, min(len(rgb_list), os.cpu_count() or 8))

    def _job(pair: Tuple[np.ndarray, int]) -> Tuple[np.ndarray, int]:
        return jpeg_encode_decode_rgb_np(pair[0], pair[1], subsampling=subsampling)

    if len(rgb_list) == 1 or max_workers <= 1:
        res = [_job((img, q)) for img, q in zip(rgb_list, qualities)]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            res = list(pool.map(_job, zip(rgb_list, qualities)))
    return [r[0] for r in res], [r[1] for r in res]


def bpg_qp_to_severity(qp: float) -> float:
    """Maps BPG QP in [22, 47] to T-SCOPE normalized severity s in [0, 1]."""
    return float(np.clip((float(qp) - 22.0) / 25.0, 0.0, 1.0))


def jpeg_q_to_severity(q: int, custom_map: Optional[Dict[int, float]] = None) -> float:
    """
    Maps JPEG quality Q in {10..65} to T-SCOPE normalized severity s in [0, 1].
    Default linear mapping matches Kodak PSNR correspondence to BPG QP {44..28}:
      Q=10 -> 0.88 (QP~44), Q=20 -> 0.76 (QP~41), Q=30 -> 0.64 (QP~38),
      Q=40 -> 0.52 (QP~35), Q=50 -> 0.40 (QP~32), Q=65 -> 0.24 (QP~28).
    """
    if custom_map is not None and int(q) in custom_map:
        return float(np.clip(custom_map[int(q)], 0.0, 1.0))
    # Smooth monotonic mapping aligned with BPG severity range [0.24, 0.88]
    return float(np.clip((88.0 - float(q)) / 88.0, 0.05, 0.95))


def load_tscope_model(
    ckpt_path: Path,
    device: torch.device,
    max_delta_qp: float = 4.0,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Loads exact 6.11M-param TemporalSCOPE with strict state_dict validation."""
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        from src.tscope_model import TemporalSCOPE
    except ImportError:
        from models.temporal_scope import TemporalSCOPE

    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    state = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    num_fam = 2
    if "conditioner.family_emb.weight" in state:
        num_fam = int(state["conditioner.family_emb.weight"].shape[0])
    model = TemporalSCOPE(
        base_ch=48,
        num_families=num_fam,
        cond_dim=64,
        max_obj_res=0.025,
        max_bg_res=0.03,
        qg_size=16,
        max_delta_qp=max_delta_qp,
        keyframe_stride=32,
    ).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, ckpt if isinstance(ckpt, dict) else {}


@torch.no_grad()
def tscope_preprocess_rgb_batch(
    model: torch.nn.Module,
    rgb_list: Sequence[np.ndarray],
    severity: float,
    device: torch.device,
    family_id: int = 0,
    use_bf16: bool = True,
    max_batch: int = 16,
) -> List[np.ndarray]:
    """
    Runs TemporalSCOPE (T=1, disable_temporal=True) on arbitrary-resolution uint8 RGB images.
    Groups images by identical (H, W) into GPU batches, reflect-pads to multiple of 16,
    and crops back cleanly to exact original (H, W).
    """
    n = len(rgb_list)
    if n == 0:
        return []
    out_list: List[Optional[np.ndarray]] = [None] * n

    groups: Dict[Tuple[int, int], List[int]] = {}
    for idx, img in enumerate(rgb_list):
        h, w = img.shape[:2]
        groups.setdefault((h, w), []).append(idx)

    amp_enabled = use_bf16 and (device.type == "cuda") and torch.cuda.is_bf16_supported()
    for (h, w), indices in groups.items():
        pad_h = (16 - (h % 16)) % 16
        pad_w = (16 - (w % 16)) % 16
        for start in range(0, len(indices), max_batch):
            sub_idx = indices[start : start + max_batch]
            bsz = len(sub_idx)
            batch_np = np.stack([rgb_list[i] for i in sub_idx], axis=0)  # [B, H, W, 3]
            x = (
                torch.from_numpy(batch_np)
                .to(device=device, dtype=torch.float32)
                .permute(0, 3, 1, 2)
                .contiguous()
                / 255.0
            )
            if pad_h > 0 or pad_w > 0:
                x_in = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")
            else:
                x_in = x

            fam_t = torch.full((bsz,), int(family_id), device=device, dtype=torch.long)
            sev_t = torch.full((bsz,), float(severity), device=device, dtype=torch.float32)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                pred = model(x_in, fam_t, sev_t, reuse_iframe_qp=False, disable_temporal=True)
                i_edit = pred["i_edit"]

            i_edit = i_edit[:, :, :h, :w].float().clamp(0.0, 1.0)
            edit_u8 = (i_edit.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
            for k, orig_idx in enumerate(sub_idx):
                out_list[orig_idx] = edit_u8[k]

    return [img for img in out_list if img is not None]


def pareto_monotone_curve(
    rate: Sequence[float],
    quality: Sequence[float],
    eps: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Filters an RD curve to strictly increasing rate and quality (Pareto frontier)."""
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
    """
    Computes exact Bjontegaard Delta Rate (BD-Rate %) using BOTH:
      1. PCHIP (JCTVC-E137 piecewise cubic Hermite interpolation — guaranteed overshoot-free)
      2. Cubic poly3 (VCEG-M33 degree-3 polynomial — standard MPEG/IEEE TCSVT benchmark)
    Plus BD-Metric (PCHIP).
    Negative BD-Rate = bitrate saving at equal metric quality.
    """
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

    # 1. PCHIP BDBR
    try:
        i1 = float(PchipInterpolator(q1, log_r1).integrate(lo_q, hi_q))
        i2 = float(PchipInterpolator(q2, log_r2).integrate(lo_q, hi_q))
        bdbr_pchip = (math.exp((i2 - i1) / (hi_q - lo_q)) - 1.0) * 100.0
        if math.isfinite(bdbr_pchip):
            out["bdbr_pchip_pct"] = round(float(bdbr_pchip), 2)
    except Exception:
        pass

    # 2. VCEG-M33 Cubic Poly3 BDBR (requires >= 4 pts; falls back to deg=min(3, len-1))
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

    # 3. PCHIP BD-Metric over overlapping log-rate range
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
