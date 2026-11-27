"""
Real BPG (Bellard libbpg) and VVC (Fraunhofer VVenC/VVdeC) codec wrappers,
differentiable YCbCr-4:2:0 8x8 DCT entropy proxy + Hybrid STE, BDBR metrics
(JCTVC-E137 PCHIP & VCEG-M33 cubic poly3), and TemporalSCOPE loader.
"""
from __future__ import annotations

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
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.interpolate import PchipInterpolator


def get_ram_tmp_root() -> str:
    """Use /dev/shm RAM disk on Linux to eliminate disk I/O bottlenecks."""
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        root = "/dev/shm/tscope_codec_tmp"
        os.makedirs(root, exist_ok=True)
        return root
    return tempfile.gettempdir()


# ---------------------------------------------------------------------------
# Real BPG (Bellard libbpg: bpgenc / bpgdec)
# ---------------------------------------------------------------------------
def bpg_encode_decode_single(
    img_uint8: np.ndarray,
    qp: int,
    bpgenc_bin: str = "bpgenc",
    bpgdec_bin: str = "bpgdec",
    chroma: str = "420",
    bit_depth: int = 8,
    tmp_root: Optional[str] = None,
) -> Tuple[np.ndarray, int]:
    """
    Encode and decode a single HxWx3 RGB uint8 image with real `bpgenc`/`bpgdec`.
    Returns `(decoded_rgb_uint8, compressed_bytes)`.
    """
    root = tmp_root or get_ram_tmp_root()
    uid = uuid.uuid4().hex
    in_png = os.path.join(root, f"in_{uid}.png")
    out_bpg = os.path.join(root, f"out_{uid}.bpg")
    out_png = os.path.join(root, f"dec_{uid}.png")
    try:
        cv2.imwrite(
            in_png,
            cv2.cvtColor(img_uint8, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_PNG_COMPRESSION, 0],
        )
        cmd_enc = [
            bpgenc_bin,
            "-q",
            str(int(qp)),
            "-f",
            str(chroma),
            "-b",
            str(int(bit_depth)),
            "-o",
            out_bpg,
            in_png,
        ]
        res_enc = subprocess.run(cmd_enc, capture_output=True)
        if res_enc.returncode != 0:
            raise RuntimeError(
                f"bpgenc failed (rc={res_enc.returncode}): {res_enc.stderr.decode('utf-8', 'ignore')}"
            )
        n_bytes = os.path.getsize(out_bpg)

        cmd_dec = [bpgdec_bin, "-o", out_png, out_bpg]
        res_dec = subprocess.run(cmd_dec, capture_output=True)
        if res_dec.returncode != 0:
            raise RuntimeError(
                f"bpgdec failed (rc={res_dec.returncode}): {res_dec.stderr.decode('utf-8', 'ignore')}"
            )
        dec_bgr = cv2.imread(out_png, cv2.IMREAD_COLOR)
        if dec_bgr is None:
            raise RuntimeError(f"Failed to read decoded BPG PNG: {out_png}")
        dec_rgb = cv2.cvtColor(dec_bgr, cv2.COLOR_BGR2RGB)
        return dec_rgb, int(n_bytes)
    finally:
        for p in (in_png, out_bpg, out_png):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass


def bpg_encode_decode_batch(
    imgs_uint8: np.ndarray,
    qps: Sequence[int] | int,
    num_workers: Optional[int] = None,
    bpgenc_bin: str = "bpgenc",
    bpgdec_bin: str = "bpgdec",
    chroma: str = "420",
    bit_depth: int = 8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parallel real BPG encode/decode over `[N, H, W, 3]` RGB uint8 images.
    Returns `(decoded_imgs_uint8 [N, H, W, 3], byte_sizes [N] int64)`.
    """
    n = len(imgs_uint8)
    if isinstance(qps, int):
        qp_list = [int(qps)] * n
    else:
        qp_list = [int(q) for q in qps]
        assert len(qp_list) == n

    workers = num_workers or max(1, (os.cpu_count() or 4))
    tmp_root = get_ram_tmp_root()

    def _job(idx: int) -> Tuple[int, np.ndarray, int]:
        dec, nb = bpg_encode_decode_single(
            imgs_uint8[idx],
            qp_list[idx],
            bpgenc_bin=bpgenc_bin,
            bpgdec_bin=bpgdec_bin,
            chroma=chroma,
            bit_depth=bit_depth,
            tmp_root=tmp_root,
        )
        return idx, dec, nb

    out_imgs = np.empty_like(imgs_uint8)
    out_bytes = np.empty((n,), dtype=np.int64)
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


# ---------------------------------------------------------------------------
# Real VVC (Fraunhofer HHI VVenC / VVdeC: vvencapp / vvdecapp)
# ---------------------------------------------------------------------------
def _rgb_to_yuv420p_bytes(img_rgb: np.ndarray) -> bytes:
    """Convert HxWx3 RGB uint8 (even H, W) to planar YUV420p (I420) bytes."""
    h, w, _ = img_rgb.shape
    assert h % 2 == 0 and w % 2 == 0, f"VVC YUV420p requires even dims, got {w}x{h}"
    yuv_i420 = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YUV_I420)
    return yuv_i420.tobytes()


def _yuv420p_bytes_to_rgb(yuv_bytes: bytes, h: int, w: int) -> np.ndarray:
    """Convert planar YUV420p (8-bit uint8 OR 10-bit uint16 from vvdecapp) back to HxWx3 RGB uint8."""
    expected_8 = (h * w * 3) // 2
    expected_10 = expected_8 * 2
    if len(yuv_bytes) >= expected_10:
        arr10 = np.frombuffer(yuv_bytes[:expected_10], dtype=np.uint16).reshape((h * 3) // 2, w)
        arr8 = np.clip((arr10.astype(np.int32) + 2) >> 2, 0, 255).astype(np.uint8)
    else:
        arr8 = np.frombuffer(yuv_bytes[:expected_8], dtype=np.uint8).reshape((h * 3) // 2, w)
    return cv2.cvtColor(arr8, cv2.COLOR_YUV2RGB_I420)


def vvc_encode_decode_single(
    img_uint8: np.ndarray,
    qp: int,
    vvenc_bin: str = "vvencapp",
    vvdec_bin: str = "vvdecapp",
    preset: str = "faster",
    qpa: int = 0,
    internal_bitdepth: int = 8,
    tmp_root: Optional[str] = None,
) -> Tuple[np.ndarray, int]:
    """
    Encode and decode a single HxWx3 RGB uint8 image with real Fraunhofer `vvencapp`/`vvdecapp`
    (all-intra single frame, YUV420p, single-threaded per process for clean multiprocessing).
    Returns `(decoded_rgb_uint8, compressed_bytes)`.
    """
    h, w, _ = img_uint8.shape
    root = tmp_root or get_ram_tmp_root()
    uid = uuid.uuid4().hex
    in_yuv = os.path.join(root, f"vin_{uid}.yuv")
    out_266 = os.path.join(root, f"vout_{uid}.266")
    out_yuv = os.path.join(root, f"vdec_{uid}.yuv")
    try:
        with open(in_yuv, "wb") as f:
            f.write(_rgb_to_yuv420p_bytes(img_uint8))

        cmd_enc = [
            vvenc_bin,
            "-i",
            in_yuv,
            "-s",
            f"{w}x{h}",
            "-c",
            "yuv420",
            "-r",
            "1",
            "-f",
            "1",
            "-q",
            str(int(qp)),
            "--qpa",
            str(int(qpa)),
            "--internal-bitdepth",
            str(int(internal_bitdepth)),
            "--preset",
            str(preset),
            "-t",
            "1",
            "-v",
            "1",
            "-o",
            out_266,
        ]
        res_enc = subprocess.run(cmd_enc, capture_output=True)
        if res_enc.returncode != 0:
            raise RuntimeError(
                f"vvencapp failed (rc={res_enc.returncode}): "
                f"{res_enc.stderr.decode('utf-8', 'ignore')} | {res_enc.stdout.decode('utf-8', 'ignore')}"
            )
        n_bytes = os.path.getsize(out_266)

        cmd_dec = [
            vvdec_bin,
            "-b",
            out_266,
            "-t",
            "1",
            "-o",
            out_yuv,
        ]
        res_dec = subprocess.run(cmd_dec, capture_output=True)
        if res_dec.returncode != 0:
            raise RuntimeError(
                f"vvdecapp failed (rc={res_dec.returncode}): "
                f"{res_dec.stderr.decode('utf-8', 'ignore')} | {res_dec.stdout.decode('utf-8', 'ignore')}"
            )
        with open(out_yuv, "rb") as f:
            dec_bytes = f.read()
        dec_rgb = _yuv420p_bytes_to_rgb(dec_bytes, h, w)
        return dec_rgb, int(n_bytes)
    finally:
        for p in (in_yuv, out_266, out_yuv):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass


def vvc_encode_decode_batch(
    imgs_uint8: np.ndarray,
    qps: Sequence[int] | int,
    num_workers: Optional[int] = None,
    vvenc_bin: str = "vvencapp",
    vvdec_bin: str = "vvdecapp",
    preset: str = "faster",
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parallel real VVC (VVenC/VVdeC) encode/decode over `[N, H, W, 3]` RGB uint8 images.
    Returns `(decoded_imgs_uint8 [N, H, W, 3], byte_sizes [N] int64)`.
    """
    n = len(imgs_uint8)
    if isinstance(qps, int):
        qp_list = [int(qps)] * n
    else:
        qp_list = [int(q) for q in qps]
        assert len(qp_list) == n

    workers = num_workers or max(1, (os.cpu_count() or 4))
    tmp_root = get_ram_tmp_root()

    def _job(idx: int) -> Tuple[int, np.ndarray, int]:
        dec, nb = vvc_encode_decode_single(
            imgs_uint8[idx],
            qp_list[idx],
            vvenc_bin=vvenc_bin,
            vvdec_bin=vvdec_bin,
            preset=preset,
            tmp_root=tmp_root,
        )
        return idx, dec, nb

    out_imgs = np.empty_like(imgs_uint8)
    out_bytes = np.empty((n,), dtype=np.int64)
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


# ---------------------------------------------------------------------------
# Differentiable YCbCr 4:2:0 8x8 DCT / Entropy Proxy + Real-BPG Hybrid STE
# ---------------------------------------------------------------------------
def _create_dct_matrix(n: int = 8) -> torch.Tensor:
    mat = torch.zeros((n, n), dtype=torch.float32)
    for k in range(n):
        for i in range(n):
            alpha = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
            mat[k, i] = alpha * math.cos(math.pi * (2 * i + 1) * k / (2.0 * n))
    return mat


class DifferentiableBPGProxy(nn.Module):
    """
    Differentiable HEVC/BPG YCbCr 4:2:0 8x8 block DCT quantization + calibrated
    C-infinity deadzone/CABAC entropy rate estimator for single-image training.
    """

    def __init__(self, block_size: int = 8) -> None:
        super().__init__()
        self.block_size = block_size
        self.register_buffer("dct_mat", _create_dct_matrix(block_size))

        u = torch.arange(block_size, dtype=torch.float32).unsqueeze(1)
        v = torch.arange(block_size, dtype=torch.float32).unsqueeze(0)
        freq_weight = 1.0 + 0.22 * (u + v)
        self.register_buffer("freq_weight", freq_weight.view(1, 1, 1, block_size, block_size))

        ac_weight = torch.ones((1, 1, 1, block_size, block_size), dtype=torch.float32)
        ac_weight[..., 0, 0] = 0.08
        self.register_buffer("ac_weight", ac_weight)

        rgb2ycbcr = torch.tensor(
            [
                [0.299000, 0.587000, 0.114000],
                [-0.168736, -0.331264, 0.500000],
                [0.500000, -0.418688, -0.081312],
            ],
            dtype=torch.float32,
        )
        ycbcr2rgb = torch.linalg.inv(rgb2ycbcr)
        self.register_buffer("rgb2ycbcr", rgb2ycbcr)
        self.register_buffer("ycbcr2rgb", ycbcr2rgb)

    def _block_dct(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        bs = self.block_size
        xb = x.view(b, c, h // bs, bs, w // bs, bs).permute(0, 1, 2, 4, 3, 5).reshape(b, c, -1, bs, bs)
        m = self.dct_mat.to(dtype=x.dtype)
        return torch.matmul(m, torch.matmul(xb, m.t()))

    def _block_idct(self, coeff: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, c, _, bs, _ = coeff.shape
        m = self.dct_mat.to(dtype=coeff.dtype)
        xb = torch.matmul(m.t(), torch.matmul(coeff, m))
        return xb.view(b, c, h // bs, w // bs, bs, bs).permute(0, 1, 2, 4, 3, 5).reshape(b, c, h, w)

    def _quant_plane(
        self,
        plane: torch.Tensor,
        q_step: torch.Tensor,
        qp: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = plane.shape
        coeff = self._block_dct(plane)
        eff_q = q_step.view(b, 1, 1, 1, 1) * self.freq_weight
        scaled = coeff / (eff_q + 1e-5)
        rounded = torch.round(scaled)
        q_coeff = scaled + (rounded - scaled).detach()
        recon = self._block_idct(q_coeff * eff_q, h, w)

        mag = torch.sqrt(scaled * scaled + 1e-6)
        gate = torch.sigmoid((mag - 0.62) / 0.22)
        rate_scale = 2.35 * torch.exp(-0.025 * (qp.view(b, 1, 1, 1, 1) - 22.0))
        plane_bpp = (rate_scale * self.ac_weight * gate * torch.log2(1.0 + mag)).mean(dim=(1, 2, 3, 4))
        return recon, plane_bpp

    def forward(self, x: torch.Tensor, qp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            qp_f = qp.float().reshape(-1)
            if qp_f.numel() == 1 and x_f.shape[0] > 1:
                qp_f = qp_f.expand(x_f.shape[0])

            ycbcr = torch.einsum("ij,bjhw->bihw", self.rgb2ycbcr, x_f)
            y_plane = ycbcr[:, 0:1]
            cbcr_full = ycbcr[:, 1:3]
            cbcr_sub = F.avg_pool2d(cbcr_full, kernel_size=2, stride=2)

            q_step_y = 0.0082 * torch.pow(2.0, (qp_f - 22.0) / 6.0)
            q_step_c = 0.0095 * torch.pow(2.0, (qp_f - 22.0) / 6.0)

            y_rec, bpp_y = self._quant_plane(y_plane, q_step_y, qp_f)
            c_rec_sub, bpp_c = self._quant_plane(cbcr_sub, q_step_c, qp_f)
            c_rec = F.interpolate(c_rec_sub, size=y_plane.shape[-2:], mode="bilinear", align_corners=False)

            ycbcr_rec = torch.cat([y_rec, c_rec], dim=1)
            rgb_rec = torch.einsum("ij,bjhw->bihw", self.ycbcr2rgb, ycbcr_rec).clamp(0.0, 1.0)
            rate_proxy_bpp = bpp_y + 0.5 * bpp_c
            return rgb_rec, rate_proxy_bpp


class HybridBPGSTE(nn.Module):
    """Algorithm 1 Straight-Through Estimator: real BPG forward + DifferentiableBPGProxy backward."""

    def __init__(self, num_workers: Optional[int] = None) -> None:
        super().__init__()
        self.proxy = DifferentiableBPGProxy(block_size=8)
        self.num_workers = num_workers or max(1, (os.cpu_count() or 4))

    def forward(
        self,
        x_edit: torch.Tensor,
        qp: torch.Tensor,
        use_real_bpg: bool = True,
    ) -> Dict[str, torch.Tensor]:
        x_proxy, rate_proxy = self.proxy(x_edit, qp)
        if not use_real_bpg:
            return {
                "x_codec": x_proxy,
                "rate_proxy_bpp": rate_proxy,
                "real_bpp": rate_proxy.detach(),
            }

        with torch.no_grad():
            imgs_np = (
                x_edit.detach().float().clamp(0.0, 1.0).permute(0, 2, 3, 1).cpu().numpy() * 255.0
            ).round().astype(np.uint8)
            qps_list = [int(round(float(q))) for q in qp.detach().cpu().reshape(-1).tolist()]
            dec_np, n_bytes = bpg_encode_decode_batch(
                imgs_np, qps_list, num_workers=self.num_workers
            )
            h, w = imgs_np.shape[1], imgs_np.shape[2]
            x_real = (
                torch.from_numpy(dec_np)
                .permute(0, 3, 1, 2)
                .to(device=x_edit.device, dtype=torch.float32)
                / 255.0
            )
            real_bpp = torch.from_numpy(n_bytes.astype(np.float32) * 8.0 / float(h * w)).to(
                device=x_edit.device
            )

        x_codec = x_proxy + (x_real - x_proxy).detach()
        return {
            "x_codec": x_codec,
            "rate_proxy_bpp": rate_proxy,
            "real_bpp": real_bpp,
        }


# ---------------------------------------------------------------------------
# Bjontegaard Delta Metrics (JCTVC-E137 PCHIP & VCEG-M33 Cubic Poly3)
# ---------------------------------------------------------------------------
def _prepare_rd_curve(rates: Sequence[float], metrics: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    r = np.asarray(rates, dtype=np.float64)
    m = np.asarray(metrics, dtype=np.float64)
    if r.ndim != 1 or m.ndim != 1 or len(r) != len(m):
        raise ValueError("Rates and metrics must be 1D arrays of equal length")
    if len(r) < 4 or not np.isfinite(r).all() or not np.isfinite(m).all():
        raise ValueError("BDBR requires at least 4 finite operating points")
    if np.any(r <= 0):
        raise ValueError("Rates must be strictly positive")
    order = np.argsort(m)
    m_s = m[order]
    log_r = np.log10(r[order])
    if len(np.unique(m_s)) < len(m_s):
        um = np.unique(m_s)
        ulr = np.array([log_r[m_s == v].mean() for v in um], dtype=np.float64)
        m_s, log_r = um, ulr
    if len(m_s) < 4:
        raise ValueError("BDBR requires at least 4 distinct metric points")
    return m_s, log_r


def bjontegaard_delta_rate_pchip(
    rate_anchor: Sequence[float],
    metric_anchor: Sequence[float],
    rate_test: Sequence[float],
    metric_test: Sequence[float],
) -> float:
    m1, lr1 = _prepare_rd_curve(rate_anchor, metric_anchor)
    m2, lr2 = _prepare_rd_curve(rate_test, metric_test)
    lo = float(max(m1.min(), m2.min()))
    hi = float(min(m1.max(), m2.max()))
    if hi <= lo:
        return float("nan")
    p1 = PchipInterpolator(m1, lr1)
    p2 = PchipInterpolator(m2, lr2)
    avg_diff = (float(p2.integrate(lo, hi)) - float(p1.integrate(lo, hi))) / (hi - lo)
    return float((10.0 ** avg_diff - 1.0) * 100.0)


def bjontegaard_delta_rate_poly3(
    rate_anchor: Sequence[float],
    metric_anchor: Sequence[float],
    rate_test: Sequence[float],
    metric_test: Sequence[float],
) -> float:
    m1, lr1 = _prepare_rd_curve(rate_anchor, metric_anchor)
    m2, lr2 = _prepare_rd_curve(rate_test, metric_test)
    lo = float(max(m1.min(), m2.min()))
    hi = float(min(m1.max(), m2.max()))
    if hi <= lo:
        return float("nan")
    p1 = np.poly1d(np.polyfit(m1, lr1, 3))
    p2 = np.poly1d(np.polyfit(m2, lr2, 3))
    pi1 = np.polyint(p1)
    pi2 = np.polyint(p2)
    int1 = float(pi1(hi) - pi1(lo))
    int2 = float(pi2(hi) - pi2(lo))
    avg_diff = (int2 - int1) / (hi - lo)
    return float((10.0 ** avg_diff - 1.0) * 100.0)


def bjontegaard_delta_metric_pchip(
    rate_anchor: Sequence[float],
    metric_anchor: Sequence[float],
    rate_test: Sequence[float],
    metric_test: Sequence[float],
) -> float:
    r1 = np.log10(np.asarray(rate_anchor, dtype=np.float64))
    m1 = np.asarray(metric_anchor, dtype=np.float64)
    r2 = np.log10(np.asarray(rate_test, dtype=np.float64))
    m2 = np.asarray(metric_test, dtype=np.float64)
    o1, o2 = np.argsort(r1), np.argsort(r2)
    r1, m1 = r1[o1], m1[o1]
    r2, m2 = r2[o2], m2[o2]
    lo = float(max(r1.min(), r2.min()))
    hi = float(min(r1.max(), r2.max()))
    if hi <= lo:
        return float("nan")
    p1 = PchipInterpolator(r1, m1)
    p2 = PchipInterpolator(r2, m2)
    return float((float(p2.integrate(lo, hi)) - float(p1.integrate(lo, hi))) / (hi - lo))


def compute_psnr_batch(orig_uint8: np.ndarray, dec_uint8: np.ndarray) -> float:
    diff = orig_uint8.astype(np.float64) - dec_uint8.astype(np.float64)
    mse = np.mean(diff * diff, axis=(1, 2, 3))
    psnrs = np.where(mse > 1e-12, 10.0 * np.log10((255.0 ** 2) / np.maximum(mse, 1e-12)), 100.0)
    return float(np.mean(psnrs))


# ---------------------------------------------------------------------------
# TemporalSCOPE Loader & Single-Frame Inference Helper
# ---------------------------------------------------------------------------
def _import_temporal_scope():
    repo_root = Path(__file__).resolve().parent.parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        from src.tscope_model import TemporalSCOPE
        return TemporalSCOPE
    except ImportError:
        from temporal_scope import TemporalSCOPE
        return TemporalSCOPE


def load_tscope_model(ckpt_path: str, device: torch.device) -> nn.Module:
    TemporalSCOPE = _import_temporal_scope()

    model = TemporalSCOPE(
        base_ch=48,
        num_families=2,
        cond_dim=64,
        max_obj_res=0.025,
        max_bg_res=0.03,
        qg_size=16,
        max_delta_qp=4.0,
        keyframe_stride=32,
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def qp_to_severity(qp: float) -> float:
    return float(min(1.0, max(0.0, (float(qp) - 22.0) / 25.0)))


@torch.no_grad()
def preprocess_tscope_images(
    model: nn.Module,
    imgs_uint8: np.ndarray,
    qp: float,
    device: torch.device,
    batch_size: int = 128,
    family_id: int = 0,
) -> Tuple[np.ndarray, Dict[str, float]]:
    import time

    model.eval()
    n = len(imgs_uint8)
    out = np.empty_like(imgs_uint8)
    sev_val = qp_to_severity(qp)

    attn_sum = 0.0
    mse_sum = 0.0
    gpu_time_s = 0.0

    if device.type == "cuda" and n > 0:
        w_x = torch.from_numpy(imgs_uint8[: min(4, n)]).permute(0, 3, 1, 2).float().to(device) / 255.0
        _ = model(
            w_x,
            torch.full((w_x.shape[0],), family_id, dtype=torch.long, device=device),
            torch.full((w_x.shape[0],), sev_val, dtype=torch.float32, device=device),
            disable_temporal=True,
        )
        torch.cuda.synchronize()

    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        x = (
            torch.from_numpy(imgs_uint8[start:end])
            .permute(0, 3, 1, 2)
            .to(device=device, dtype=torch.float32)
            / 255.0
        )
        bs = x.shape[0]
        fam = torch.full((bs,), family_id, dtype=torch.long, device=device)
        sev = torch.full((bs,), sev_val, dtype=torch.float32, device=device)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = model(x, fam, sev, disable_temporal=True)
        if device.type == "cuda":
            torch.cuda.synchronize()
        gpu_time_s += time.perf_counter() - t0

        x_edit = res["i_edit"].clamp(0.0, 1.0)
        eff_attn = res["eff_attn_map"]
        attn_sum += float(eff_attn.mean().item()) * bs
        mse_sum += float(F.mse_loss(x_edit, x).item()) * bs

        edit_np = (x_edit.permute(0, 2, 3, 1).cpu().numpy() * 255.0).round().astype(np.uint8)
        out[start:end] = edit_np

    stats = {
        "mean_eff_attn": round(attn_sum / max(1, n), 5),
        "mean_edit_mse": round(mse_sum / max(1, n), 6),
        "preprocess_gpu_time_s": round(gpu_time_s, 4),
        "preprocess_ms_per_img": round((gpu_time_s * 1000.0) / max(1, n), 4),
        "severity": round(sev_val, 4),
        "family_id": int(family_id),
    }
    return out, stats
