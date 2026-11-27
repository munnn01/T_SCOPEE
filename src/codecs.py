"""
Standard Image Codec Wrappers (BPG, JPEG, VVC/VVenC) and Differentiable BPG Proxy + STE.

Designed for apples-to-apples image compression benchmarking against Lu et al. (IEEE TCSVT 2024):
  - `BPGCodec`: Bellard `bpgenc` / `bpgdec` (HEVC Intra, QP in {44, 41, 37, 34, 31, 28}).
  - `JPEGCodec`: Pillow (`libjpeg-turbo`) or OpenCV JPEG (Q in {10, 20, 30, 40, 50, 65}).
  - `VVCCodec`: Fraunhofer HHI `vvencapp` / `vvdecapp` (VVC All-Intra, QP in {43, 40, 37, 32, 28}).
  - `DifferentiableBPGProxy` & `HybridBPGSTE`: Single-image 8x8 block DCT quantization +
    calibrated C-infinity deadzone entropy rate estimator for end-to-end STE training.
"""

from __future__ import annotations

import io
import math
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


ImageLike = Union[torch.Tensor, np.ndarray, Image.Image]


@dataclass
class CodecResult:
    """Output bundle from a real image codec encode/decode round-trip."""

    recon: np.ndarray  # H x W x 3 uint8 RGB
    bpp: float
    num_bytes: int
    height: int
    width: int
    codec: str
    quality_param: Union[int, float]

    def to_tensor(
        self,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Converts `recon` uint8 `[H, W, 3]` to `[3, H, W]` float tensor in `[0, 1]`."""
        t = torch.from_numpy(np.ascontiguousarray(self.recon)).permute(2, 0, 1)
        t = t.to(device=device, dtype=dtype) / 255.0
        return t


def to_uint8_rgb(img: ImageLike) -> np.ndarray:
    """Converts PIL.Image, `[3, H, W]` float tensor in `[0, 1]`, or HWC numpy array to uint8 RGB."""
    if isinstance(img, Image.Image):
        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        return np.ascontiguousarray(arr)
    if isinstance(img, torch.Tensor):
        t = img.detach().cpu()
        if t.dim() == 4:
            if t.shape[0] != 1:
                raise ValueError(f"Expected single image tensor, got batch shape {tuple(t.shape)}")
            t = t[0]
        if t.dim() != 3 or t.shape[0] != 3:
            raise ValueError(f"Expected [3, H, W] RGB tensor, got {tuple(t.shape)}")
        arr = (torch.clamp(t.float(), 0.0, 1.0).permute(1, 2, 0).numpy() * 255.0).round()
        return np.ascontiguousarray(arr.astype(np.uint8))
    if isinstance(img, np.ndarray):
        arr = img
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected [H, W, 3] RGB array, got {arr.shape}")
        if np.issubdtype(arr.dtype, np.floating):
            scale = 255.0 if arr.max() <= 1.0 + 1e-5 else 1.0
            arr = np.clip(arr * scale, 0.0, 255.0).round().astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)
        return np.ascontiguousarray(arr)
    raise TypeError(f"Unsupported image type: {type(img)}")


def _rgb_to_yuv420p(rgb: np.ndarray) -> Tuple[bytes, int, int]:
    """Converts `[H, W, 3]` uint8 RGB to planar YUV420p (BT.601 studio/full-safe clipped)."""
    h, w, _ = rgb.shape
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        rgb = np.pad(rgb, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    hp, wp, _ = rgb.shape

    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)

    y = np.clip(np.round(0.299 * r + 0.587 * g + 0.114 * b), 0, 255).astype(np.uint8)
    u_full = -0.168736 * r - 0.331264 * g + 0.500000 * b + 128.0
    v_full = 0.500000 * r - 0.418688 * g - 0.081312 * b + 128.0

    u = np.clip(
        np.round(u_full.reshape(hp // 2, 2, wp // 2, 2).mean(axis=(1, 3))), 0, 255
    ).astype(np.uint8)
    v = np.clip(
        np.round(v_full.reshape(hp // 2, 2, wp // 2, 2).mean(axis=(1, 3))), 0, 255
    ).astype(np.uint8)
    return y.tobytes() + u.tobytes() + v.tobytes(), hp, wp


def _yuv420p_to_rgb(raw: bytes, hp: int, wp: int, orig_h: int, orig_w: int) -> np.ndarray:
    """Converts planar YUV420p bytes back to `[orig_h, orig_w, 3]` uint8 RGB."""
    y_size = hp * wp
    uv_size = (hp // 2) * (wp // 2)
    buf = np.frombuffer(raw, dtype=np.uint8)
    if buf.size < y_size + 2 * uv_size:
        raise RuntimeError(
            f"Truncated YUV420p buffer: got {buf.size} bytes, expected {y_size + 2 * uv_size}"
        )
    y = buf[:y_size].reshape(hp, wp).astype(np.float32)
    u = buf[y_size : y_size + uv_size].reshape(hp // 2, wp // 2).astype(np.float32)
    v = buf[y_size + uv_size : y_size + 2 * uv_size].reshape(hp // 2, wp // 2).astype(np.float32)

    u_up = np.repeat(np.repeat(u, 2, axis=0), 2, axis=1) - 128.0
    v_up = np.repeat(np.repeat(v, 2, axis=0), 2, axis=1) - 128.0

    r = np.clip(np.round(y + 1.402000 * v_up), 0, 255).astype(np.uint8)
    g = np.clip(np.round(y - 0.344136 * u_up - 0.714136 * v_up), 0, 255).astype(np.uint8)
    b = np.clip(np.round(y + 1.772000 * u_up), 0, 255).astype(np.uint8)
    rgb = np.stack([r, g, b], axis=-1)
    return np.ascontiguousarray(rgb[:orig_h, :orig_w, :])


class BPGCodec:
    """Bellard `libbpg` (`bpgenc` / `bpgdec`) wrapper measuring exact bitstream bpp."""

    def __init__(
        self,
        bpgenc_path: Optional[str] = None,
        bpgdec_path: Optional[str] = None,
        chroma_fmt: str = "420",
        bit_depth: int = 8,
        encoder: str = "x265",
        compression_level: Optional[int] = None,
    ) -> None:
        self.bpgenc_path = bpgenc_path or shutil.which("bpgenc")
        self.bpgdec_path = bpgdec_path or shutil.which("bpgdec")
        self.chroma_fmt = str(chroma_fmt)
        self.bit_depth = int(bit_depth)
        self.encoder = str(encoder)
        self.compression_level = compression_level

    def is_available(self) -> bool:
        return bool(
            self.bpgenc_path
            and self.bpgdec_path
            and Path(self.bpgenc_path).exists()
            and Path(self.bpgdec_path).exists()
        )

    def encode_decode(self, img: ImageLike, qp: int) -> CodecResult:
        if not self.is_available():
            raise RuntimeError(
                "BPG binaries (`bpgenc` and `bpgdec`) were not found in PATH or configured paths."
            )
        rgb = to_uint8_rgb(img)
        h, w, _ = rgb.shape
        qp_int = int(round(qp))
        if not (0 <= qp_int <= 51):
            raise ValueError(f"BPG QP must be in [0, 51], got {qp_int}")

        with tempfile.TemporaryDirectory(prefix="bpg_") as td:
            in_png = Path(td) / "in.png"
            out_bpg = Path(td) / "out.bpg"
            out_png = Path(td) / "out.png"
            Image.fromarray(rgb, mode="RGB").save(in_png, format="PNG", compress_level=1)

            cmd_enc = [
                str(self.bpgenc_path),
                "-q",
                str(qp_int),
                "-f",
                self.chroma_fmt,
                "-b",
                str(self.bit_depth),
                "-e",
                self.encoder,
            ]
            if self.compression_level is not None:
                cmd_enc += ["-m", str(int(self.compression_level))]
            cmd_enc += ["-o", str(out_bpg), str(in_png)]
            subprocess.run(cmd_enc, check=True, capture_output=True)

            num_bytes = out_bpg.stat().st_size
            bpp = (num_bytes * 8.0) / float(h * w)

            cmd_dec = [str(self.bpgdec_path), "-o", str(out_png), str(out_bpg)]
            subprocess.run(cmd_dec, check=True, capture_output=True)

            with Image.open(out_png) as dec_im:
                recon = np.ascontiguousarray(np.asarray(dec_im.convert("RGB"), dtype=np.uint8))

        return CodecResult(
            recon=recon,
            bpp=bpp,
            num_bytes=num_bytes,
            height=h,
            width=w,
            codec="bpg",
            quality_param=qp_int,
        )

    def encode_decode_batch(
        self,
        images: Sequence[ImageLike],
        qp: int,
        max_workers: Optional[int] = None,
    ) -> List[CodecResult]:
        if len(images) <= 1:
            return [self.encode_decode(im, qp) for im in images]
        workers = max_workers or min(len(images), max(2, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda im: self.encode_decode(im, qp), images))


class JPEGCodec:
    """In-memory JPEG codec wrapper using Pillow (`libjpeg-turbo`) or OpenCV."""

    def __init__(
        self,
        backend: str = "pillow",
        subsampling: Union[int, str] = "4:2:0",
        optimize: bool = False,
    ) -> None:
        backend_norm = backend.strip().lower()
        if backend_norm not in ("pillow", "pil", "cv2", "opencv"):
            raise ValueError(f"Unsupported JPEG backend '{backend}'. Expected 'pillow' or 'cv2'.")
        self.backend = "pillow" if backend_norm in ("pillow", "pil") else "cv2"
        self.subsampling = subsampling
        self.optimize = bool(optimize)

    def is_available(self) -> bool:
        if self.backend == "pillow":
            return True
        try:
            import cv2  # noqa: F401

            return True
        except ImportError:
            return False

    def encode_decode(self, img: ImageLike, quality: int) -> CodecResult:
        rgb = to_uint8_rgb(img)
        h, w, _ = rgb.shape
        q_int = int(round(quality))
        if not (1 <= q_int <= 100):
            raise ValueError(f"JPEG quality must be in [1, 100], got {q_int}")

        if self.backend == "pillow":
            buf = io.BytesIO()
            Image.fromarray(rgb, mode="RGB").save(
                buf,
                format="JPEG",
                quality=q_int,
                subsampling=self.subsampling,
                optimize=self.optimize,
            )
            payload = buf.getvalue()
            num_bytes = len(payload)
            buf.seek(0)
            with Image.open(buf) as dec_im:
                recon = np.ascontiguousarray(np.asarray(dec_im.convert("RGB"), dtype=np.uint8))
        else:
            import cv2

            bgr = rgb[:, :, ::-1]
            ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), q_int])
            if not ok:
                raise RuntimeError("cv2.imencode('.jpg', ...) failed")
            num_bytes = int(encoded.size)
            dec_bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if dec_bgr is None:
                raise RuntimeError("cv2.imdecode failed")
            recon = np.ascontiguousarray(dec_bgr[:, :, ::-1])

        bpp = (num_bytes * 8.0) / float(h * w)
        return CodecResult(
            recon=recon,
            bpp=bpp,
            num_bytes=num_bytes,
            height=h,
            width=w,
            codec="jpeg",
            quality_param=q_int,
        )

    def encode_decode_batch(
        self,
        images: Sequence[ImageLike],
        quality: int,
        max_workers: Optional[int] = None,
    ) -> List[CodecResult]:
        if len(images) <= 1:
            return [self.encode_decode(im, quality) for im in images]
        workers = max_workers or min(len(images), max(2, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda im: self.encode_decode(im, quality), images))


class VVCCodec:
    """Fraunhofer HHI VVenC / VVdeC (`vvencapp` / `vvdecapp`) all-intra image codec wrapper."""

    def __init__(
        self,
        vvenc_path: Optional[str] = None,
        vvdec_path: Optional[str] = None,
        preset: str = "faster",
        threads: int = 1,
    ) -> None:
        self.vvenc_path = vvenc_path or shutil.which("vvencapp")
        self.vvdec_path = vvdec_path or shutil.which("vvdecapp")
        self.preset = str(preset)
        self.threads = max(1, int(threads))

    def is_available(self) -> bool:
        return bool(
            self.vvenc_path
            and self.vvdec_path
            and Path(self.vvenc_path).exists()
            and Path(self.vvdec_path).exists()
        )

    def encode_decode(self, img: ImageLike, qp: int) -> CodecResult:
        if not self.is_available():
            raise RuntimeError(
                "VVC binaries (`vvencapp` and `vvdecapp`) were not found in PATH or configured paths."
            )
        rgb = to_uint8_rgb(img)
        h, w, _ = rgb.shape
        qp_int = int(round(qp))
        if not (0 <= qp_int <= 63):
            raise ValueError(f"VVC QP must be in [0, 63], got {qp_int}")

        yuv_bytes, hp, wp = _rgb_to_yuv420p(rgb)

        with tempfile.TemporaryDirectory(prefix="vvc_") as td:
            in_yuv = Path(td) / "in.yuv"
            out_266 = Path(td) / "out.266"
            out_yuv = Path(td) / "out.yuv"
            in_yuv.write_bytes(yuv_bytes)

            cmd_enc = [
                str(self.vvenc_path),
                "-i",
                str(in_yuv),
                "-s",
                f"{wp}x{hp}",
                "-c",
                "yuv420",
                "-r",
                "1",
                "-f",
                "1",
                "--preset",
                self.preset,
                "-q",
                str(qp_int),
                "--IntraPeriod=1",
                "-t",
                str(self.threads),
                "-o",
                str(out_266),
            ]
            subprocess.run(cmd_enc, check=True, capture_output=True)

            num_bytes = out_266.stat().st_size
            bpp = (num_bytes * 8.0) / float(h * w)

            cmd_dec = [
                str(self.vvdec_path),
                "-b",
                str(out_266),
                "-o",
                str(out_yuv),
            ]
            subprocess.run(cmd_dec, check=True, capture_output=True)
            recon = _yuv420p_to_rgb(out_yuv.read_bytes(), hp=hp, wp=wp, orig_h=h, orig_w=w)

        return CodecResult(
            recon=recon,
            bpp=bpp,
            num_bytes=num_bytes,
            height=h,
            width=w,
            codec="vvc",
            quality_param=qp_int,
        )

    def encode_decode_batch(
        self,
        images: Sequence[ImageLike],
        qp: int,
        max_workers: Optional[int] = None,
    ) -> List[CodecResult]:
        if len(images) <= 1:
            return [self.encode_decode(im, qp) for im in images]
        workers = max_workers or min(len(images), max(2, os.cpu_count() or 4))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda im: self.encode_decode(im, qp), images))


def create_dct_matrix(
    n: int = 8,
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Orthonormal 1D DCT-II matrix of size NxN for block transform simulation."""
    mat = torch.zeros((n, n), device=device, dtype=dtype)
    for k in range(n):
        for i in range(n):
            alpha = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
            mat[k, i] = alpha * math.cos(math.pi * (2 * i + 1) * k / (2.0 * n))
    return mat


class DifferentiableBPGProxy(nn.Module):
    """
    Single-image differentiable 8x8 block DCT quantization + calibrated deadzone entropy
    rate estimator adapted from T-SCOPE v3 for BPG Straight-Through Estimator (STE) training.

    Accepts `[B, 3, H, W]` images in `[0, 1]` (arbitrary `H, W`, reflect-padded to multiples of 8)
    and scalar or `[B]` `qp` (or normalized `severity` in `[0, 1]`).
    """

    def __init__(
        self,
        block_size: int = 8,
        base_q_step: float = 0.008,
        rate_gain: float = 1.45 * 1.659,
        rate_decay: float = 0.0300,
    ) -> None:
        super().__init__()
        self.block_size = int(block_size)
        self.base_q_step = float(base_q_step)
        self.rate_gain = float(rate_gain)
        self.rate_decay = float(rate_decay)

        dct_1d = create_dct_matrix(self.block_size)
        self.register_buffer("dct_mat", dct_1d)

        u = torch.arange(self.block_size, dtype=torch.float32).unsqueeze(1)
        v = torch.arange(self.block_size, dtype=torch.float32).unsqueeze(0)
        freq_weight = 1.0 + 0.25 * (u + v)
        self.register_buffer(
            "freq_weight", freq_weight.view(1, 1, 1, self.block_size, self.block_size)
        )

        ac_intra_weight = torch.ones(
            (1, 1, 1, self.block_size, self.block_size), dtype=torch.float32
        )
        ac_intra_weight[..., 0, 0] = 0.12
        self.register_buffer("ac_intra_weight", ac_intra_weight)

    def block_dct2d(self, x: torch.Tensor) -> torch.Tensor:
        """Applies 2D DCT to non-overlapping 8x8 blocks of x `[B, C, H, W]`."""
        b, c, h, w = x.shape
        bs = self.block_size
        x_blocks = x.view(b, c, h // bs, bs, w // bs, bs).permute(0, 1, 2, 4, 3, 5)
        x_blocks = x_blocks.reshape(b, c, -1, bs, bs)
        dct_m = self.dct_mat.to(device=x.device, dtype=x.dtype)
        return torch.matmul(dct_m, torch.matmul(x_blocks, dct_m.t()))

    def block_idct2d(self, coeff: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """Applies 2D IDCT to 8x8 block coefficients `[B, C, N_blocks, 8, 8]`."""
        b, c, _, bs, _ = coeff.shape
        dct_m = self.dct_mat.to(device=coeff.device, dtype=coeff.dtype)
        blocks = torch.matmul(dct_m.t(), torch.matmul(coeff, dct_m))
        blocks = blocks.view(b, c, h // bs, w // bs, bs, bs).permute(0, 1, 2, 4, 3, 5)
        return blocks.reshape(b, c, h, w)

    def forward(
        self,
        image: torch.Tensor,
        qp: Optional[Union[int, float, torch.Tensor]] = None,
        severity: Optional[Union[float, torch.Tensor]] = None,
        qp_offset_map: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            image: `[B, 3, H, W]` in `[0, 1]`.
            qp: BPG QP in `[0, 51]` (scalar or `[B]`). Mutually exclusive with `severity`.
            severity: Normalized severity in `[0, 1]` mapping to `qp = 22 + 25 * severity`.
            qp_offset_map: Optional `[B, H_qg, W_qg]` spatial delta-QP map.

        Returns:
            Dict with `"image_recon"` (`[B, 3, H, W]` in `[0, 1]`) and `"rate_proxy_bpp"` (`[B]`).
        """
        if image.dim() != 4:
            raise ValueError(f"Expected 4D [B, 3, H, W] image tensor, got {tuple(image.shape)}")
        if qp is None and severity is None:
            raise ValueError("Provide either `qp` or `severity` to DifferentiableBPGProxy.")

        b, _, h, w = image.shape
        bs = self.block_size
        pad_h = (bs - (h % bs)) % bs
        pad_w = (bs - (w % bs)) % bs

        calc_dtype = (
            torch.float32 if image.dtype in (torch.float16, torch.bfloat16) else image.dtype
        )
        with torch.amp.autocast(device_type=image.device.type, enabled=False):
            x = image.to(dtype=calc_dtype) if image.dtype != calc_dtype else image
            if pad_h > 0 or pad_w > 0:
                pad_mode = "reflect" if (h > pad_h and w > pad_w) else "replicate"
                x_pad = F.pad(x, (0, pad_w, 0, pad_h), mode=pad_mode)
            else:
                x_pad = x
            hp, wp = x_pad.shape[-2], x_pad.shape[-1]
            nb_h, nb_w = hp // bs, wp // bs

            if qp is not None:
                if isinstance(qp, torch.Tensor):
                    qp_t = qp.to(device=image.device, dtype=calc_dtype).reshape(-1)
                else:
                    qp_t = torch.tensor([float(qp)], device=image.device, dtype=calc_dtype)
            else:
                assert severity is not None
                if isinstance(severity, torch.Tensor):
                    sev_t = severity.to(device=image.device, dtype=calc_dtype).reshape(-1)
                else:
                    sev_t = torch.tensor([float(severity)], device=image.device, dtype=calc_dtype)
                qp_t = 22.0 + 25.0 * torch.clamp(sev_t, 0.0, 1.0)

            if qp_t.numel() == 1 and b > 1:
                qp_t = qp_t.expand(b)

            base_qp = qp_t.view(b, 1, 1, 1)
            if qp_offset_map is not None:
                d_qp = qp_offset_map.to(device=image.device, dtype=calc_dtype)
                if d_qp.dim() == 3:
                    d_qp = d_qp.unsqueeze(1)
                d_qp_8x8 = F.interpolate(d_qp, size=(nb_h, nb_w), mode="nearest")
                d_qp_8x8 = torch.clamp(d_qp_8x8, min=-0.18 * 51.0, max=0.14 * 51.0)
            else:
                d_qp_8x8 = torch.zeros(
                    (b, 1, nb_h, nb_w), device=image.device, dtype=calc_dtype
                )

            block_qp = torch.clamp(base_qp + d_qp_8x8, min=0.0, max=51.0)
            q_step = self.base_q_step * torch.pow(2.0, (block_qp - 22.0) / 6.0)
            q_step_flat = q_step.view(b, 1, -1, 1, 1)

            coeff = self.block_dct2d(x_pad)
            effective_q = q_step_flat * self.freq_weight.to(device=image.device, dtype=calc_dtype)

            scaled = coeff / (effective_q + 1e-5)
            rounded = torch.round(scaled)
            quantized = scaled + (rounded - scaled).detach()

            recon_coeff = quantized * effective_q
            x_recon_pad = self.block_idct2d(recon_coeff, hp, wp)
            x_recon = torch.clamp(x_recon_pad[:, :, :h, :w], 0.0, 1.0)

            mag = torch.sqrt(scaled * scaled + 1e-6)
            gate = torch.sigmoid((mag - 0.65) / 0.22)
            qp_flat = block_qp.view(b, 1, -1, 1, 1)
            rate_scale = self.rate_gain * torch.exp(-self.rate_decay * (qp_flat - 22.0))
            rate_weight = self.ac_intra_weight.to(device=image.device, dtype=calc_dtype)
            rate_bpp = (rate_scale * rate_weight * gate * torch.log2(1.0 + mag)).mean(
                dim=(1, 2, 3, 4)
            )

        return {
            "image_recon": x_recon,
            "rate_proxy_bpp": rate_bpp,
        }


class HybridBPGSTE(nn.Module):
    """
    Straight-Through Estimator (STE) combining real `BPGCodec` forward reconstruction & bitrate
    with `DifferentiableBPGProxy` backward gradients (analogous to Lu et al. Alg. 1 & T-SCOPE v3).
    """

    def __init__(
        self,
        use_real_bpg_in_forward: bool = True,
        bpg_codec: Optional[BPGCodec] = None,
        proxy: Optional[DifferentiableBPGProxy] = None,
    ) -> None:
        super().__init__()
        self.codec = bpg_codec or BPGCodec()
        self.proxy = proxy or DifferentiableBPGProxy()
        self.use_real_bpg = bool(use_real_bpg_in_forward and self.codec.is_available())

    def forward(
        self,
        image: torch.Tensor,
        qp: Union[int, float, torch.Tensor],
        qp_offset_map: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        proxy_out = self.proxy(image, qp=qp, qp_offset_map=qp_offset_map)
        if not self.use_real_bpg:
            return proxy_out

        b = image.shape[0]
        if isinstance(qp, torch.Tensor):
            qp_list = [int(round(float(v))) for v in qp.detach().reshape(-1).tolist()]
            if len(qp_list) == 1 and b > 1:
                qp_list = qp_list * b
        else:
            qp_list = [int(round(float(qp)))] * b

        def _encode_one(idx: int) -> Tuple[torch.Tensor, float]:
            res = self.codec.encode_decode(image[idx].detach(), qp=qp_list[idx])
            return res.to_tensor(device=image.device, dtype=proxy_out["image_recon"].dtype), res.bpp

        if b > 1:
            workers = min(b, max(2, os.cpu_count() or 4), 8)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_encode_one, range(b)))
        else:
            results = [_encode_one(0)]

        real_recon = torch.stack([r[0] for r in results], dim=0)
        real_bpp = torch.tensor(
            [r[1] for r in results],
            device=image.device,
            dtype=proxy_out["rate_proxy_bpp"].dtype,
        )

        x_proxy = proxy_out["image_recon"]
        r_proxy = proxy_out["rate_proxy_bpp"]
        return {
            "image_recon": x_proxy + (real_recon - x_proxy).detach(),
            "rate_proxy_bpp": r_proxy + (real_bpp - r_proxy).detach(),
            "rate_real_bpp": real_bpp,
        }
