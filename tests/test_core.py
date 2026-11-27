"""
Core unit and smoke tests for T-SCOPE vs Lu et al. (IEEE TCSVT 2024) benchmark codebase.

Verifies:
  1. `src/bd_metrics.py` PCHIP & cubic poly3 BD-Rate and BD-Metric against all 21 vector-extracted
     benchmark curves (29 BD comparisons) in `data/lu2024_reference.json` plus analytical edge cases.
  2. `src/tscope_model.py` exact parameter count (6,108,814), `strict=True` checkpoint loading
     (when `TSCOPE_CKPT_PATH` is provided), 4D `[1, 3, 256, 256]` and odd-resolution
     `[1, 3, 131, 197]` forward passes, and `TSCOPESingleImageWrapper` BPG/VVC/JPEG conditioning.
  3. `src/codecs.py` `JPEGCodec` real encode/decode round-trip, YUV420p conversion round-trip,
     and `DifferentiableBPGProxy` / `HybridBPGSTE` forward + backward gradient flow.
  4. `scripts/plot_comparison_curves.py` end-to-end figure generation in both PDF-only fallback
     mode and full real-results mode (all 7 PNG figures + `plot_manifest.json`).
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.plot_comparison_curves import generate_all_plots
from src.bd_metrics import (
    bd_metric_pchip,
    bd_metric_poly3,
    bd_rate_pchip,
    bd_rate_poly3,
    compute_rd_summary,
)
from src.codecs import (
    BPGCodec,
    DifferentiableBPGProxy,
    HybridBPGSTE,
    JPEGCodec,
    VVCCodec,
    _rgb_to_yuv420p,
    _yuv420p_to_rgb,
)
from src.tscope_model import (
    TSCOPESingleImageWrapper,
    TemporalSCOPE,
    count_parameters,
    load_tscope_checkpoint,
    qp_to_severity,
)


REF_JSON = REPO_ROOT / "data" / "lu2024_reference.json"
RESULTS_DIR = REPO_ROOT / "results"
OPTIONAL_CKPT = Path(os.environ.get("TSCOPE_CKPT_PATH", "")) if os.environ.get("TSCOPE_CKPT_PATH") else None


# ---------------------------------------------------------------------------
# 1. BD-Rate & BD-Metric verification against Lu et al. (2024) reference JSON
# ---------------------------------------------------------------------------

def test_bd_metrics_match_lu2024_reference_all_figures() -> None:
    ref = json.loads(REF_JSON.read_text(encoding="utf-8"))
    checked = 0
    for fig_name, fig_data in ref["rd_figures"].items():
        curves = fig_data["curves"]
        for comp in fig_data.get("bd_comparisons", []):
            a_pts = curves[comp["anchor_curve"]]["points"]
            t_pts = curves[comp["test_curve"]]["points"]
            r_a = [p["bpp"] for p in a_pts]
            m_a = [p["metric"] for p in a_pts]
            r_t = [p["bpp"] for p in t_pts]
            m_t = [p["metric"] for p in t_pts]

            got_poly3 = bd_rate_poly3(r_a, m_a, r_t, m_t)
            got_pchip = bd_rate_pchip(r_a, m_a, r_t, m_t)
            got_bdm = bd_metric_pchip(r_a, m_a, r_t, m_t)

            assert abs(got_poly3 - comp["computed_bd_rate_poly3_pct"]) <= 0.06, (
                f"{fig_name} {comp['test_curve']} vs {comp['anchor_curve']} poly3 mismatch: "
                f"got {got_poly3:.4f}, expected {comp['computed_bd_rate_poly3_pct']}"
            )
            assert abs(got_pchip - comp["computed_bd_rate_pchip_pct"]) <= 0.06, (
                f"{fig_name} {comp['test_curve']} vs {comp['anchor_curve']} pchip mismatch: "
                f"got {got_pchip:.4f}, expected {comp['computed_bd_rate_pchip_pct']}"
            )
            assert abs(got_bdm - comp["computed_bd_metric_pchip"]) <= 0.005, (
                f"{fig_name} {comp['test_curve']} vs {comp['anchor_curve']} bd_metric mismatch: "
                f"got {got_bdm:.5f}, expected {comp['computed_bd_metric_pchip']}"
            )
            checked += 1

    assert checked == 29, f"Expected all 29 BD comparisons in reference JSON, checked {checked}"


def test_bd_metrics_analytical_identities_and_edge_cases() -> None:
    rates = [0.10, 0.20, 0.40, 0.80]
    metrics = [0.30, 0.35, 0.39, 0.41]

    summary_same = compute_rd_summary(rates, metrics, rates, metrics)
    for k, v in summary_same.items():
        assert abs(v) < 1e-9, f"Expected 0 for {k}, got {v}"

    scaled_rates = [0.80 * r for r in rates]
    assert abs(bd_rate_pchip(rates, metrics, scaled_rates, metrics) - (-20.0)) < 1e-6
    assert abs(bd_rate_poly3(rates, metrics, scaled_rates, metrics) - (-20.0)) < 1e-6

    shifted_metrics = [m + 2.5 for m in metrics]
    assert abs(bd_metric_pchip(rates, metrics, rates, shifted_metrics) - 2.5) < 1e-6
    assert abs(bd_metric_poly3(rates, metrics, rates, shifted_metrics) - 2.5) < 1e-6

    assert math.isnan(bd_rate_pchip(rates, [0.1, 0.2, 0.3, 0.4], rates, [0.5, 0.6, 0.7, 0.8]))

    with pytest.raises(ValueError):
        bd_rate_pchip([0.0, 0.2, 0.4], [0.1, 0.2, 0.3], [0.1, 0.2, 0.4], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        bd_rate_pchip([0.1, 0.2], [0.1, 0.2], [0.1, 0.2], [0.1, 0.2])


# ---------------------------------------------------------------------------
# 2. T-SCOPE model architecture, strict=True checkpoint load, & T=1 wrapper
# ---------------------------------------------------------------------------

def test_tscope_architecture_and_single_image_wrapper() -> None:
    model = TemporalSCOPE()
    assert count_parameters(model) == 6_108_814

    wrapper = TSCOPESingleImageWrapper(model).eval()
    fam_bpg, sev_bpg = qp_to_severity(34, codec="bpg")
    assert int(fam_bpg.item()) == 0 and abs(float(sev_bpg.item()) - 0.48) < 1e-6

    fam_vvc, sev_vvc = qp_to_severity(37, codec="vvc")
    assert int(fam_vvc.item()) == 0 and abs(float(sev_vvc.item()) - 0.60) < 1e-6

    fam_jpg_lo, sev_jpg_lo = qp_to_severity(10, codec="jpeg")
    fam_jpg_hi, sev_jpg_hi = qp_to_severity(65, codec="jpeg")
    assert int(fam_jpg_lo.item()) == 1 and int(fam_jpg_hi.item()) == 1
    assert float(sev_jpg_lo.item()) > float(sev_jpg_hi.item())

    with torch.no_grad():
        x_std = torch.rand(1, 3, 256, 256)
        y_std = wrapper(x_std, qp=34, codec="bpg")
        assert y_std.shape == (1, 3, 256, 256)
        assert float(y_std.min()) >= 0.0 and float(y_std.max()) <= 1.0

        x_odd = torch.rand(1, 3, 131, 197)
        out_odd = wrapper(x_odd, qp=37, codec="bpg", return_dict=True)
        assert out_odd["i_edit"].shape == (1, 3, 131, 197)
        assert out_odd["attn_map"].shape == (1, 1, 131, 197)
        assert torch.isfinite(out_odd["i_edit"]).all()


@pytest.mark.skipif(
    OPTIONAL_CKPT is None or not OPTIONAL_CKPT.is_file(),
    reason="Set TSCOPE_CKPT_PATH to run strict checkpoint load test",
)
def test_tscope_strict_checkpoint_load_and_smoke_forward() -> None:
    assert OPTIONAL_CKPT is not None
    model, meta = load_tscope_checkpoint(
        OPTIONAL_CKPT, device="cpu", strict=True, eval_mode=True, return_metadata=True
    )
    assert count_parameters(model) == 6_108_814
    assert meta.get("schema_version") == 3

    wrapper = TSCOPESingleImageWrapper(model)
    x = torch.rand(1, 3, 256, 256)
    with torch.no_grad():
        y = wrapper(x, qp=34, codec="bpg")
    assert y.shape == (1, 3, 256, 256)
    assert torch.isfinite(y).all()
    assert float(y.min()) >= 0.0 and float(y.max()) <= 1.0
    assert float((y - x).abs().mean()) > 1e-4


# ---------------------------------------------------------------------------
# 3. Codecs & Differentiable BPG Proxy
# ---------------------------------------------------------------------------

def test_jpeg_codec_and_yuv420p_helpers() -> None:
    rng = np.random.default_rng(42)
    h, w = 129, 193
    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    img = np.stack(
        [
            0.5 + 0.4 * np.sin(8 * xx) + 0.05 * rng.standard_normal((h, w)),
            0.5 + 0.4 * np.cos(8 * yy) + 0.05 * rng.standard_normal((h, w)),
            0.3 + 0.5 * (xx * yy),
        ],
        axis=-1,
    )
    img_u8 = np.clip(img * 255.0, 0, 255).round().astype(np.uint8)

    jpeg = JPEGCodec(backend="pillow")
    assert jpeg.is_available()
    bpps = []
    for q in (10, 20, 40, 65):
        res = jpeg.encode_decode(img_u8, quality=q)
        assert res.recon.shape == (h, w, 3)
        assert res.recon.dtype == np.uint8
        assert res.bpp > 0.0
        bpps.append(res.bpp)
    assert bpps[0] < bpps[1] < bpps[2] < bpps[3], f"Expected monotonic JPEG bpp, got {bpps}"

    smooth_u8 = np.clip(
        np.stack(
            [0.5 + 0.4 * np.sin(8 * xx), 0.5 + 0.4 * np.cos(8 * yy), 0.3 + 0.5 * (xx * yy)],
            axis=-1,
        )
        * 255.0,
        0,
        255,
    ).round().astype(np.uint8)
    yuv_bytes, hp, wp = _rgb_to_yuv420p(smooth_u8)
    assert hp % 2 == 0 and wp % 2 == 0
    rgb_rec = _yuv420p_to_rgb(yuv_bytes, hp=hp, wp=wp, orig_h=h, orig_w=w)
    assert rgb_rec.shape == (h, w, 3)
    assert float(np.abs(rgb_rec.astype(np.float32) - smooth_u8.astype(np.float32)).mean()) < 1.5

    assert isinstance(BPGCodec().is_available(), bool)
    assert isinstance(VVCCodec().is_available(), bool)


def test_differentiable_bpg_proxy_and_ste_gradients() -> None:
    proxy = DifferentiableBPGProxy(block_size=8)
    x = torch.rand(2, 3, 130, 195, requires_grad=True)
    qp = torch.tensor([31.0, 41.0])
    out = proxy(x, qp=qp)
    assert out["image_recon"].shape == x.shape
    assert out["rate_proxy_bpp"].shape == (2,)
    assert torch.isfinite(out["image_recon"]).all()
    assert torch.isfinite(out["rate_proxy_bpp"]).all()
    assert float(out["rate_proxy_bpp"][0]) > float(out["rate_proxy_bpp"][1])

    loss = out["rate_proxy_bpp"].mean() + (out["image_recon"] - x.detach()).pow(2).mean()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert float(x.grad.abs().sum()) > 0.0

    ste = HybridBPGSTE(use_real_bpg_in_forward=False)
    out_ste = ste(torch.rand(1, 3, 64, 64), qp=34)
    assert out_ste["image_recon"].shape == (1, 3, 64, 64)


# ---------------------------------------------------------------------------
# 4. Plotting script end-to-end smoke tests (PDF-only + Real Results)
# ---------------------------------------------------------------------------

def test_plot_comparison_curves_smoke() -> None:
    with tempfile.TemporaryDirectory() as td:
        out_empty = Path(td) / "curves_pdf_only"
        manifest_empty = generate_all_plots(
            ref_path=REF_JSON,
            results_dir=Path(td) / "empty_results",
            output_dir=out_empty,
            dpi=120,
        )
        for fname in (
            "coco_bpg_detection.png",
            "coco_jpeg_detection.png",
            "imagenet_bpg_classification.png",
            "imagenet_vvc_classification.png",
            "inter_task_transfer.png",
            "master_bdbr_summary.png",
        ):
            p = out_empty / fname
            assert p.is_file() and p.stat().st_size > 10_000, f"Missing or tiny plot: {fname}"
            assert fname in manifest_empty["figures"]
        assert (out_empty / "plot_manifest.json").is_file()

        if (RESULTS_DIR / "detection" / "coco_detection_summary.json").is_file():
            out_real = Path(td) / "curves_real"
            manifest_real = generate_all_plots(
                ref_path=REF_JSON,
                results_dir=RESULTS_DIR,
                output_dir=out_real,
                dpi=120,
            )
            for fname in (
                "coco_bpg_detection.png",
                "coco_jpeg_detection.png",
                "imagenet_bpg_classification.png",
                "imagenet_vvc_classification.png",
                "inter_task_transfer.png",
                "kodak_hvs_comparison.png",
                "master_bdbr_summary.png",
            ):
                p = out_real / fname
                assert p.is_file() and p.stat().st_size > 10_000, f"Missing or tiny real plot: {fname}"
                assert fname in manifest_real["figures"]
            assert (out_real / "plot_manifest.json").is_file()
