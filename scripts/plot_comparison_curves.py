#!/usr/bin/env python3
"""
Publication-Grade Comparison Plotting Script for T-SCOPE vs Lu et al. (IEEE TCSVT 2024).

Reads:
  - `data/lu2024_reference.json` (verbatim tables + vector-extracted RD curves from Lu et al. 2024)
  - Real A100 experiment result JSONs under `results/`:
      * `results/detection/coco_detection_summary.json`
      * `results/detection/kodak_hvs_and_complexity.json`
      * `results/classification/imagenet_classification_summary.json`
      * `results/inter_task/inter_task_summary.json`

Generates 7 crisp 300-DPI PNG figures + `plot_manifest.json` under `assets/curves/`:
  1. `coco_bpg_detection.png`          — COCO 2017 val (5,000 imgs, BPG): FCOS, Faster R-CNN (v1 & v2), RetinaNet
  2. `coco_jpeg_detection.png`         — COCO 2017 val (5,000 imgs, JPEG): FCOS, Faster R-CNN (v1 & v2)
  3. `imagenet_bpg_classification.png` — ImageNet-1k val (10k, BPG): ResNet50, Swin-T, ViT-B/16
  4. `imagenet_vvc_classification.png` — ImageNet-1k val (5k, VVC/VVenC): ResNet50, ResNeSt50
  5. `inter_task_transfer.png`         — 6-panel Fig. 7(d-i) mirror (BPG): Det->Cls, Det->Seg, Det->Pose, Cls->Det, Cls->Seg, Cls->Pose
  6. `kodak_hvs_comparison.png`        — Kodak (24 PNGs, BPG): MS-SSIM, LPIPS-VGG, PSNR + Lu et al. HVS BDBR annotations
  7. `master_bdbr_summary.png`         — Horizontal grouped bar chart summarizing per-backbone BD-Rate (%) across every benchmark & codec
  8. `plot_manifest.json`              — Machine-readable manifest of all generated figures and exact BDBR numbers
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# ---------------------------------------------------------------------------
# Publication Styling (colorblind-friendly, crisp 300-DPI typography)
# ---------------------------------------------------------------------------

def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.8,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "axes.labelweight": "normal",
            "legend.fontsize": 7.8,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "grid.color": "#94A3B8",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.14,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


COLORS = {
    "pdf_anchor": "#64748B",     # Slate grey
    "pdf_npp": "#2563EB",        # Royal blue
    "meas_anchor": "#1E293B",    # Deep charcoal
    "tscope_zs": "#D97706",      # Warm amber
    "tscope_ft": "#DC2626",      # Vivid crimson
    "v2_anchor": "#475569",      # Cool slate (secondary backbone anchor)
    "v2_ft": "#0F766E",          # Deep teal (secondary backbone FT/transfer)
    "green_bg": "#ECFDF5",       # Subtle saving-zone tint
}


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _sort_xy(xs: Sequence[float], ys: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    order = np.argsort(x)
    return x[order], y[order]


def _get_pdf_curve(ref: Dict[str, Any], fig_key: str, curve_name: str) -> Tuple[np.ndarray, np.ndarray]:
    pts = ref["rd_figures"][fig_key]["curves"][curve_name]["points"]
    return _sort_xy([float(p["bpp"]) for p in pts], [float(p["metric"]) for p in pts])


def _get_pdf_bdbr(ref: Dict[str, Any], fig_key: str, anchor_name: str, test_name: str) -> Optional[float]:
    for cmp_item in ref["rd_figures"][fig_key].get("bd_comparisons", []):
        if cmp_item["anchor_curve"] == anchor_name and cmp_item["test_curve"] == test_name:
            val = cmp_item.get("paper_reported_bdbr_pct")
            return float(val) if val is not None else None
    return None


def _extract_points(variant_obj: Dict[str, Any], metric_key: str) -> Tuple[np.ndarray, np.ndarray]:
    pts = variant_obj.get("points", [])
    return _sort_xy([float(p["bpp"]) for p in pts], [float(p[metric_key]) for p in pts])


def _format_log_bpp_axis(ax: plt.Axes, ticks: Sequence[float]) -> None:
    ax.set_xscale("log")
    ax.set_xticks(list(ticks))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())


def _fmt_pct(val: Optional[float], digits: int = 2) -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val:+.{digits}f}%"


def _add_badge(ax: plt.Axes, text: str, loc: str = "upper left") -> None:
    pos = {
        "upper left": (0.03, 0.96, "left", "top"),
        "upper right": (0.97, 0.96, "right", "top"),
        "lower right": (0.97, 0.04, "right", "bottom"),
        "lower left": (0.03, 0.04, "left", "bottom"),
    }[loc]
    ax.text(
        pos[0],
        pos[1],
        text,
        transform=ax.transAxes,
        ha=pos[2],
        va=pos[3],
        fontsize=7.6,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.94, linewidth=0.8),
        zorder=10,
    )


# ---------------------------------------------------------------------------
# Figure 1: COCO 2017 val — BPG Detection (3 panels)
# ---------------------------------------------------------------------------

def _plot_coco_bpg_detection(
    ref: Dict[str, Any],
    det_summary: Optional[Dict[str, Any]],
    output_dir: Path,
    dpi: int,
) -> Dict[str, Any]:
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.1))
    fig_meta: Dict[str, Any] = {}

    panels = [
        ("fcos", "FCOS (ResNet50-FPN)", "BPG+FCOS", "Ours+FCOS", False),
        ("frcnn_v1", "Faster R-CNN (ResNet50-FPN v1 & v2)", "BPG+Faster RCNN", "Ours+Faster RCNN", True),
        ("retinanet_v1", "RetinaNet (ResNet50-FPN)", "BPG+RetinaNet", "Ours+RetinaNet", False),
    ]

    bpg_bb = det_summary.get("bpg", {}).get("backbones", {}) if det_summary else {}

    for ax, (bb_key, title, a_pdf, n_pdf, include_v2) in zip(axes, panels):
        xa, ya = _get_pdf_curve(ref, "Fig. 5(a)", a_pdf)
        xn, yn = _get_pdf_curve(ref, "Fig. 5(a)", n_pdf)
        lu_bd = _get_pdf_bdbr(ref, "Fig. 5(a)", a_pdf, n_pdf)

        ax.plot(xa, ya, linestyle="--", marker="o", markersize=4.8, linewidth=1.6,
                color=COLORS["pdf_anchor"], alpha=0.85, label="BPG Anchor [Lu PDF]", zorder=2)
        ax.plot(xn, yn, linestyle="-", marker="s", markersize=5.0, linewidth=2.0,
                color=COLORS["pdf_npp"], label=f"Lu et al. (2024) NPP [PDF] ({_fmt_pct(lu_bd, 1)})", zorder=3)

        entry: Dict[str, Any] = {"lu2024_paper_bdbr_pct": lu_bd}
        if bb_key in bpg_bb:
            vars_d = bpg_bb[bb_key]["variants"]
            x_ma, y_ma = _extract_points(vars_d["anchor"], "mAP")
            x_zs, y_zs = _extract_points(vars_d["tscope_zeroshot"], "mAP")
            x_ft, y_ft = _extract_points(vars_d["tscope_det_ft"], "mAP")
            zs_bd = vars_d["tscope_zeroshot"]["bdbr_map_pchip_pct"]
            ft_bd = vars_d["tscope_det_ft"]["bdbr_map_pchip_pct"]
            v1_tag = " v1" if include_v2 else ""

            ax.plot(x_ma, y_ma, linestyle=":", marker="^", markersize=5.6, markerfacecolor="white",
                    markeredgewidth=1.4, linewidth=1.8, color=COLORS["meas_anchor"],
                    label=f"BPG Anchor{v1_tag} [Measured]", zorder=4)
            ax.plot(x_zs, y_zs, linestyle="-.", marker="D", markersize=5.0, linewidth=1.9,
                    color=COLORS["tscope_zs"], label=f"T-SCOPE Zero-Shot{v1_tag} ({_fmt_pct(zs_bd)})", zorder=5)
            ax.plot(x_ft, y_ft, linestyle="-", marker="*", markersize=8.2, linewidth=2.4,
                    color=COLORS["tscope_ft"], label=f"T-SCOPE-Det (FT){v1_tag} ({_fmt_pct(ft_bd)})", zorder=6)

            entry["tscope_zs_bdbr_pchip_pct"] = zs_bd
            entry["tscope_ft_bdbr_pchip_pct"] = ft_bd

            if include_v2 and "frcnn_v2" in bpg_bb:
                v2_d = bpg_bb["frcnn_v2"]["variants"]
                x_a2, y_a2 = _extract_points(v2_d["anchor"], "mAP")
                x_f2, y_f2 = _extract_points(v2_d["tscope_det_ft"], "mAP")
                ft2_bd = v2_d["tscope_det_ft"]["bdbr_map_pchip_pct"]
                zs2_bd = v2_d["tscope_zeroshot"]["bdbr_map_pchip_pct"]
                ax.plot(x_a2, y_a2, linestyle=":", marker="v", markersize=5.2, markerfacecolor="white",
                        markeredgewidth=1.3, linewidth=1.6, color=COLORS["v2_anchor"],
                        label="BPG Anchor v2 [Measured]", zorder=4)
                ax.plot(x_f2, y_f2, linestyle="-", marker="P", markersize=6.0, linewidth=2.2,
                        color=COLORS["v2_ft"], label=f"T-SCOPE-Det (FT) v2 ({_fmt_pct(ft2_bd)})", zorder=6)
                entry["frcnn_v2_zs_bdbr_pchip_pct"] = zs2_bd
                entry["frcnn_v2_ft_bdbr_pchip_pct"] = ft2_bd

        _format_log_bpp_axis(ax, [0.08, 0.15, 0.3, 0.6, 1.2])
        ax.set_xlim(0.065, 1.55)
        ax.set_ylim(0.175, 0.48 if include_v2 else 0.435)
        ax.set_title(title)
        ax.set_xlabel("Bitrate (bpp, log scale)")
        ax.set_ylabel("COCO mAP@[0.50:0.95]")
        ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=7.5)
        fig_meta[bb_key] = entry

    fig.suptitle(
        "Object Detection on COCO 2017 val (5,000 imgs, Real Bellard BPG m=8) — Per-Backbone RD Curves",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.025,
        "Note: T-SCOPE evaluated at native COCO resolution (FP32+TF32); Lu et al. PDF curves upsampled inputs to 1333x800 prior to BPG (lower nominal bpp). Each BDBR (PCHIP) is measured vs. its own matched BPG anchor.",
        ha="center",
        fontsize=8.3,
        color="#475569",
        style="italic",
    )
    fig.tight_layout()
    out_p = output_dir / "coco_bpg_detection.png"
    fig.savefig(out_p, dpi=dpi)
    plt.close(fig)
    return fig_meta


# ---------------------------------------------------------------------------
# Figure 2: COCO 2017 val — JPEG Cross-Codec Detection (2 panels)
# ---------------------------------------------------------------------------

def _plot_coco_jpeg_detection(
    ref: Dict[str, Any],
    det_summary: Optional[Dict[str, Any]],
    output_dir: Path,
    dpi: int,
) -> Dict[str, Any]:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))
    fig_meta: Dict[str, Any] = {}

    panels = [
        ("fcos", "FCOS (ResNet50-FPN)", "JPEG+FCOS", "Ours(Trans.)+FCOS", False),
        ("frcnn_v1", "Faster R-CNN (ResNet50-FPN v1 & v2)", "JPEG+Faster RCNN", "Ours(Trans.)+Faster RCNN", True),
    ]

    jpeg_bb = det_summary.get("jpeg", {}).get("backbones", {}) if det_summary else {}

    for ax, (bb_key, title, a_pdf, n_pdf, include_v2) in zip(axes, panels):
        xa, ya = _get_pdf_curve(ref, "Fig. 7(b)", a_pdf)
        xn, yn = _get_pdf_curve(ref, "Fig. 7(b)", n_pdf)
        lu_bd = _get_pdf_bdbr(ref, "Fig. 7(b)", a_pdf, n_pdf)

        ax.plot(xa, ya, linestyle="--", marker="o", markersize=5.0, linewidth=1.6,
                color=COLORS["pdf_anchor"], alpha=0.85, label="JPEG Anchor [Lu PDF]", zorder=2)
        ax.plot(xn, yn, linestyle="-", marker="s", markersize=5.2, linewidth=2.0,
                color=COLORS["pdf_npp"], label=f"Lu et al. (2024) Trans. [PDF] (>{abs(lu_bd):.1f}% sav.)" if lu_bd else "Lu et al. (2024) Trans. [PDF]", zorder=3)

        entry: Dict[str, Any] = {"lu2024_paper_bdbr_pct": lu_bd}
        if bb_key in jpeg_bb:
            vars_d = jpeg_bb[bb_key]["variants"]
            x_ma, y_ma = _extract_points(vars_d["anchor"], "mAP")
            x_zs, y_zs = _extract_points(vars_d["tscope_zeroshot"], "mAP")
            x_ft, y_ft = _extract_points(vars_d["tscope_det_ft"], "mAP")
            zs_bd = vars_d["tscope_zeroshot"]["bdbr_map_pchip_pct"]
            ft_bd = vars_d["tscope_det_ft"]["bdbr_map_pchip_pct"]
            v1_tag = " v1" if include_v2 else ""

            ax.plot(x_ma, y_ma, linestyle=":", marker="^", markersize=5.6, markerfacecolor="white",
                    markeredgewidth=1.4, linewidth=1.8, color=COLORS["meas_anchor"],
                    label=f"JPEG Anchor{v1_tag} [Measured]", zorder=4)
            ax.plot(x_zs, y_zs, linestyle="-.", marker="D", markersize=5.0, linewidth=1.9,
                    color=COLORS["tscope_zs"], label=f"T-SCOPE Zero-Shot{v1_tag} ({_fmt_pct(zs_bd)})", zorder=5)
            ax.plot(x_ft, y_ft, linestyle="-", marker="*", markersize=8.2, linewidth=2.4,
                    color=COLORS["tscope_ft"], label=f"T-SCOPE-Det (FT){v1_tag} ({_fmt_pct(ft_bd)})", zorder=6)

            entry["tscope_zs_bdbr_pchip_pct"] = zs_bd
            entry["tscope_ft_bdbr_pchip_pct"] = ft_bd

            if include_v2 and "frcnn_v2" in jpeg_bb:
                v2_d = jpeg_bb["frcnn_v2"]["variants"]
                x_a2, y_a2 = _extract_points(v2_d["anchor"], "mAP")
                x_f2, y_f2 = _extract_points(v2_d["tscope_det_ft"], "mAP")
                ft2_bd = v2_d["tscope_det_ft"]["bdbr_map_pchip_pct"]
                zs2_bd = v2_d["tscope_zeroshot"]["bdbr_map_pchip_pct"]
                ax.plot(x_a2, y_a2, linestyle=":", marker="v", markersize=5.2, markerfacecolor="white",
                        markeredgewidth=1.3, linewidth=1.6, color=COLORS["v2_anchor"],
                        label="JPEG Anchor v2 [Measured]", zorder=4)
                ax.plot(x_f2, y_f2, linestyle="-", marker="P", markersize=6.0, linewidth=2.2,
                        color=COLORS["v2_ft"], label=f"T-SCOPE-Det (FT) v2 ({_fmt_pct(ft2_bd)})", zorder=6)
                entry["frcnn_v2_zs_bdbr_pchip_pct"] = zs2_bd
                entry["frcnn_v2_ft_bdbr_pchip_pct"] = ft2_bd

        ax.set_xlim(0.26, 1.33)
        ax.set_ylim(0.08, 0.46 if include_v2 else 0.43)
        ax.set_title(title)
        ax.set_xlabel("Bitrate (bpp)")
        ax.set_ylabel("COCO mAP@[0.50:0.95]")
        ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=7.8)
        fig_meta[bb_key] = entry

    fig.suptitle(
        "Zero-Shot Cross-Codec Detection on COCO 2017 val (5,000 imgs, JPEG libjpeg-turbo 4:2:0, Q ∈ {10..65})",
        fontsize=12.6,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.025,
        "Note: T-SCOPE-Det (FT) was trained strictly on BPG and transferred zero-shot to JPEG via PSNR-matched severity conditioning.",
        ha="center",
        fontsize=8.4,
        color="#475569",
        style="italic",
    )
    fig.tight_layout()
    out_p = output_dir / "coco_jpeg_detection.png"
    fig.savefig(out_p, dpi=dpi)
    plt.close(fig)
    return fig_meta


# ---------------------------------------------------------------------------
# Figure 3: ImageNet-1k val — BPG Classification (3 panels)
# ---------------------------------------------------------------------------

def _plot_imagenet_bpg_classification(
    ref: Dict[str, Any],
    cls_summary: Optional[Dict[str, Any]],
    output_dir: Path,
    dpi: int,
) -> Dict[str, Any]:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))
    fig_meta: Dict[str, Any] = {}

    panels = [
        ("resnet50", "ResNet50 (IMAGENET1K_V1)", "BPG+ResNet50", "Ours+ResNet50", (48.0, 76.5)),
        ("swin_t", "Swin-T (IMAGENET1K_V1)", "BPG+Swin Transformer", "Ours+Swin Transformer", (50.0, 80.5)),
        ("vit_b_16", "ViT-B/16 (IMAGENET1K_V1)", "BPG+Vision Transformer", "Ours+Vision Transformer", (57.5, 81.5)),
    ]

    bpg_bb = cls_summary.get("bpg", {}).get("backbones", {}) if cls_summary else {}

    for ax, (bb_key, title, a_pdf, n_pdf, ylim) in zip(axes, panels):
        xa, ya = _get_pdf_curve(ref, "Fig. 5(b)", a_pdf)
        xn, yn = _get_pdf_curve(ref, "Fig. 5(b)", n_pdf)
        lu_bd = _get_pdf_bdbr(ref, "Fig. 5(b)", a_pdf, n_pdf)

        ax.plot(xa, ya, linestyle="--", marker="o", markersize=4.8, linewidth=1.6,
                color=COLORS["pdf_anchor"], alpha=0.85, label="BPG Anchor [Lu PDF]", zorder=2)
        ax.plot(xn, yn, linestyle="-", marker="s", markersize=5.0, linewidth=2.0,
                color=COLORS["pdf_npp"], label=f"Lu et al. (2024) NPP [PDF] ({_fmt_pct(lu_bd, 1)})", zorder=3)

        entry: Dict[str, Any] = {"lu2024_paper_bdbr_pct": lu_bd}
        if bb_key in bpg_bb:
            vars_d = bpg_bb[bb_key]["variants"]
            x_ma, y_ma = _extract_points(vars_d["anchor"], "top1_acc")
            x_zs, y_zs = _extract_points(vars_d["tscope_zeroshot"], "top1_acc")
            x_ft, y_ft = _extract_points(vars_d["tscope_cls_ft"], "top1_acc")
            zs_bd = vars_d["tscope_zeroshot"]["bdbr_top1_pchip_pct"]
            ft_bd = vars_d["tscope_cls_ft"]["bdbr_top1_pchip_pct"]

            ax.plot(x_ma, y_ma, linestyle=":", marker="^", markersize=5.6, markerfacecolor="white",
                    markeredgewidth=1.4, linewidth=1.8, color=COLORS["meas_anchor"],
                    label="BPG Anchor [Measured 10k]", zorder=4)
            ax.plot(x_zs, y_zs, linestyle="-.", marker="D", markersize=5.0, linewidth=1.9,
                    color=COLORS["tscope_zs"], label=f"T-SCOPE Zero-Shot ({_fmt_pct(zs_bd)})", zorder=5)
            ax.plot(x_ft, y_ft, linestyle="-", marker="*", markersize=8.2, linewidth=2.4,
                    color=COLORS["tscope_ft"], label=f"T-SCOPE-Cls (FT) ({_fmt_pct(ft_bd)})", zorder=6)

            entry["tscope_zs_bdbr_pchip_pct"] = round(zs_bd, 2)
            entry["tscope_ft_bdbr_pchip_pct"] = round(ft_bd, 2)

        ax.set_xlim(0.12, 1.40)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.set_xlabel("Bitrate (bpp)")
        ax.set_ylabel("Top-1 Accuracy (%)")
        ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=7.6)
        fig_meta[bb_key] = entry

    fig.suptitle(
        "Image Classification on ImageNet-1k val (10,000 stratified imgs, 1,000 classes, Real BPG QP ∈ {44..28})",
        fontsize=12.8,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.025,
        "Note: T-SCOPE-Cls (FT) trained with frozen ResNet50 teacher on 39,500 disjoint train imgs (0% val overlap) and transfers zero-shot to Swin-T (-22.48%) & ViT-B/16 (-16.99%).",
        ha="center",
        fontsize=8.3,
        color="#475569",
        style="italic",
    )
    fig.tight_layout()
    out_p = output_dir / "imagenet_bpg_classification.png"
    fig.savefig(out_p, dpi=dpi)
    plt.close(fig)
    return fig_meta


# ---------------------------------------------------------------------------
# Figure 4: ImageNet-1k val — VVC Cross-Codec Classification (2 panels)
# ---------------------------------------------------------------------------

def _plot_imagenet_vvc_classification(
    ref: Dict[str, Any],
    cls_summary: Optional[Dict[str, Any]],
    output_dir: Path,
    dpi: int,
) -> Dict[str, Any]:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))
    fig_meta: Dict[str, Any] = {}

    panels = [
        ("resnet50", "ResNet50 (IMAGENET1K_V1)", "VVC+ResNet50", "Ours(Trans.)+ResNet50", (26.0, 76.0)),
        ("resnest50d", "ResNeSt50 (timm resnest50d)", "VVC+ResNeSt50", "Ours(Trans.)+ResNeSt50", (35.0, 81.5)),
    ]

    vvc_bb = cls_summary.get("vvc", {}).get("backbones", {}) if cls_summary else {}

    for ax, (bb_key, title, a_pdf, n_pdf, ylim) in zip(axes, panels):
        xa, ya = _get_pdf_curve(ref, "Fig. 7(c)", a_pdf)
        xn, yn = _get_pdf_curve(ref, "Fig. 7(c)", n_pdf)
        lu_bd = _get_pdf_bdbr(ref, "Fig. 7(c)", a_pdf, n_pdf)

        ax.plot(xa, ya, linestyle="--", marker="o", markersize=5.0, linewidth=1.6,
                color=COLORS["pdf_anchor"], alpha=0.85, label="VVC Anchor [Lu PDF]", zorder=2)
        ax.plot(xn, yn, linestyle="-", marker="s", markersize=5.2, linewidth=2.0,
                color=COLORS["pdf_npp"], label=f"Lu et al. (2024) Trans. [PDF] (>{abs(lu_bd):.1f}% sav.)" if lu_bd else "Lu et al. (2024) Trans. [PDF]", zorder=3)

        entry: Dict[str, Any] = {"lu2024_paper_bdbr_pct": lu_bd}
        if bb_key in vvc_bb:
            vars_d = vvc_bb[bb_key]["variants"]
            x_ma, y_ma = _extract_points(vars_d["anchor"], "top1_acc")
            x_zs, y_zs = _extract_points(vars_d["tscope_zeroshot"], "top1_acc")
            x_ft, y_ft = _extract_points(vars_d["tscope_cls_ft"], "top1_acc")
            zs_bd = vars_d["tscope_zeroshot"]["bdbr_top1_pchip_pct"]
            ft_bd = vars_d["tscope_cls_ft"]["bdbr_top1_pchip_pct"]

            ax.plot(x_ma, y_ma, linestyle=":", marker="^", markersize=5.6, markerfacecolor="white",
                    markeredgewidth=1.4, linewidth=1.8, color=COLORS["meas_anchor"],
                    label="VVC Anchor [Measured 5k]", zorder=4)
            ax.plot(x_zs, y_zs, linestyle="-.", marker="D", markersize=5.0, linewidth=1.9,
                    color=COLORS["tscope_zs"], label=f"T-SCOPE Zero-Shot ({_fmt_pct(zs_bd)})", zorder=5)
            ax.plot(x_ft, y_ft, linestyle="-", marker="*", markersize=8.2, linewidth=2.4,
                    color=COLORS["tscope_ft"], label=f"T-SCOPE-Cls (FT) ({_fmt_pct(ft_bd)})", zorder=6)

            entry["tscope_zs_bdbr_pchip_pct"] = round(zs_bd, 2)
            entry["tscope_ft_bdbr_pchip_pct"] = round(ft_bd, 2)

        _format_log_bpp_axis(ax, [0.08, 0.15, 0.3, 0.6, 1.2])
        ax.set_xlim(0.072, 1.45)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.set_xlabel("Bitrate (bpp, log scale)")
        ax.set_ylabel("Top-1 Accuracy (%)")
        ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=7.8)
        fig_meta[bb_key] = entry

    fig.suptitle(
        "Zero-Shot Cross-Codec Classification on ImageNet-1k val (5,000 stratified imgs, Real VVC / VVenC v1.12.1)",
        fontsize=12.6,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.025,
        "Note: T-SCOPE-Cls (FT) trained strictly on BPG and evaluated zero-shot on Fraunhofer VVenC v1.12.1 (QP ∈ {43,40,37,32,28}); Lu et al. Fig. 7(c) evaluated VVenC at lower nominal bpp (preset/flags unspecified).",
        ha="center",
        fontsize=8.3,
        color="#475569",
        style="italic",
    )
    fig.tight_layout()
    out_p = output_dir / "imagenet_vvc_classification.png"
    fig.savefig(out_p, dpi=dpi)
    plt.close(fig)
    return fig_meta


# ---------------------------------------------------------------------------
# Figure 5: Inter-Task Transfer (6-panel 2x3 Fig. 7d-i mirror on BPG)
# ---------------------------------------------------------------------------

def _plot_inter_task_transfer(
    ref: Dict[str, Any],
    det_summary: Optional[Dict[str, Any]],
    inter_summary: Optional[Dict[str, Any]],
    output_dir: Path,
    dpi: int,
) -> Dict[str, Any]:
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.6))
    fig_meta: Dict[str, Any] = {}

    # Panel (d): Det -> Cls (ResNet50, ImageNet 10k)
    ax = axes[0, 0]
    xa, ya = _get_pdf_curve(ref, "Fig. 7(d)", "BPG+ResNet50")
    xn, yn = _get_pdf_curve(ref, "Fig. 7(d)", "Ours(Trans.)+ResNet50")
    lu_bd = _get_pdf_bdbr(ref, "Fig. 7(d)", "BPG+ResNet50", "Ours(Trans.)+ResNet50")
    ax.plot(xa, ya, "--o", ms=4.5, lw=1.5, color=COLORS["pdf_anchor"], alpha=0.85, label="BPG Anchor [Lu PDF]")
    ax.plot(xn, yn, "-s", ms=4.8, lw=1.9, color=COLORS["pdf_npp"], label=f"Lu et al. Trans. [PDF] ({_fmt_pct(lu_bd, 1)})")
    e_d: Dict[str, Any] = {"lu2024_paper_bdbr_pct": lu_bd}
    if inter_summary:
        r50 = inter_summary["det_to_cls_imagenet"]["backbones"]["resnet50"]["variants"]
        x_ma, y_ma = _extract_points(r50["anchor"], "top1_acc")
        x_zs, y_zs = _extract_points(r50["tscope_zeroshot"], "top1_acc")
        x_tr, y_tr = _extract_points(r50["tscope_det_to_cls"], "top1_acc")
        zs_bd = r50["tscope_zeroshot"]["bdbr_pchip_pct"]
        tr_bd = r50["tscope_det_to_cls"]["bdbr_pchip_pct"]
        ax.plot(x_ma, y_ma, ":^", ms=5.4, mfc="white", mew=1.3, lw=1.7, color=COLORS["meas_anchor"], label="BPG Anchor [Measured 10k]")
        ax.plot(x_zs, y_zs, "-.D", ms=4.8, lw=1.8, color=COLORS["tscope_zs"], label=f"T-SCOPE Zero-Shot ({_fmt_pct(zs_bd)})")
        ax.plot(x_tr, y_tr, "-*", ms=8.0, lw=2.3, color=COLORS["tscope_ft"], label=f"T-SCOPE Det→Cls ({_fmt_pct(tr_bd)})")
        e_d.update({"tscope_zs_bdbr_pchip_pct": zs_bd, "tscope_transfer_bdbr_pchip_pct": tr_bd})
        swin_bd = inter_summary["det_to_cls_imagenet"]["backbones"]["swin_t"]["variants"]["tscope_det_to_cls"]["bdbr_pchip_pct"]
        vit_bd = inter_summary["det_to_cls_imagenet"]["backbones"]["vit_b_16"]["variants"]["tscope_det_to_cls"]["bdbr_pchip_pct"]
        _add_badge(ax, f"Bonus Det→Cls:\nSwin-T: {swin_bd:+.2f}% | ViT-B/16: {vit_bd:+.2f}%", loc="upper left")
    _format_log_bpp_axis(ax, [0.15, 0.3, 0.6, 1.2])
    ax.set_xlim(0.13, 1.50)
    ax.set_ylim(47.0, 77.0)
    ax.set_title("(d) Det → Cls: ResNet50 (ImageNet 10k)")
    ax.set_xlabel("Bitrate (bpp, log scale)")
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=7.3)
    fig_meta["det_to_cls_resnet50"] = e_d

    # Panel (e): Det -> Seg (PSPNet & DeepLabv3, VOC 2012 val)
    ax = axes[0, 1]
    xa, ya = _get_pdf_curve(ref, "Fig. 7(e)", "Base+PSPNet")
    xn, yn = _get_pdf_curve(ref, "Fig. 7(e)", "Ours(Trans.)+PSPNet")
    lu_bd = _get_pdf_bdbr(ref, "Fig. 7(e)", "Base+PSPNet", "Ours(Trans.)+PSPNet")
    ax.plot(xa, ya, "--o", ms=4.5, lw=1.5, color=COLORS["pdf_anchor"], alpha=0.85, label="BPG Anchor [Lu PDF, PSPNet]")
    ax.plot(xn, yn, "-s", ms=4.8, lw=1.9, color=COLORS["pdf_npp"], label=f"Lu et al. Trans. [PDF] ({_fmt_pct(lu_bd, 1)})")
    e_e: Dict[str, Any] = {"lu2024_paper_bdbr_pct": lu_bd}
    if inter_summary:
        psp = inter_summary["semantic_segmentation_voc2012"]["backbones"]["pspnet_r50_d8"]["variants"]
        dlv = inter_summary["semantic_segmentation_voc2012"]["backbones"]["deeplabv3_r50"]["variants"]
        x_ma, y_ma = _extract_points(psp["anchor"], "mIoU")
        x_zs, y_zs = _extract_points(psp["tscope_zeroshot"], "mIoU")
        x_p, y_p = _extract_points(psp["tscope_det_to_seg"], "mIoU")
        x_da, y_da = _extract_points(dlv["anchor"], "mIoU")
        x_d, y_d = _extract_points(dlv["tscope_det_to_seg"], "mIoU")
        zs_bd = psp["tscope_zeroshot"]["bdbr_pchip_pct"]
        p_bd = psp["tscope_det_to_seg"]["bdbr_pchip_pct"]
        d_bd = dlv["tscope_det_to_seg"]["bdbr_pchip_pct"]
        ax.plot(x_ma, y_ma, ":^", ms=5.2, mfc="white", mew=1.3, lw=1.7, color=COLORS["meas_anchor"], label="BPG Anchor PSPNet [VOC]")
        ax.plot(x_zs, y_zs, "-.D", ms=4.6, lw=1.7, color=COLORS["tscope_zs"], label=f"T-SCOPE ZS PSPNet ({_fmt_pct(zs_bd)})")
        ax.plot(x_p, y_p, "-*", ms=7.8, lw=2.3, color=COLORS["tscope_ft"], label=f"T-SCOPE Det→Seg PSPNet ({_fmt_pct(p_bd)})")
        ax.plot(x_da, y_da, ":v", ms=4.8, mfc="white", mew=1.2, lw=1.4, color=COLORS["v2_anchor"], alpha=0.85, label="BPG Anchor DeepLabv3 [VOC]")
        ax.plot(x_d, y_d, "-P", ms=5.6, lw=2.1, color=COLORS["v2_ft"], label=f"T-SCOPE Det→Seg DeepLabv3 ({_fmt_pct(d_bd)})")
        e_e.update({
            "pspnet_zs_bdbr_pchip_pct": zs_bd,
            "pspnet_transfer_bdbr_pchip_pct": p_bd,
            "deeplabv3_transfer_bdbr_pchip_pct": d_bd,
        })
    _format_log_bpp_axis(ax, [0.06, 0.12, 0.25, 0.5, 1.0])
    ax.set_xlim(0.05, 1.60)
    ax.set_ylim(20.0, 82.0)
    ax.set_title("(e) Det → Seg: PSPNet & DeepLabv3 (VOC 2012)")
    ax.set_xlabel("Bitrate (bpp, log scale)")
    ax.set_ylabel("Segmentation mIoU (%)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=6.9)
    fig_meta["det_to_seg"] = e_e

    # Panel (f): Det -> Pose (DeepPose-R50, COCO Keypoints)
    ax = axes[0, 2]
    xa, ya = _get_pdf_curve(ref, "Fig. 7(f)", "BPG+Deeppose")
    xn, yn = _get_pdf_curve(ref, "Fig. 7(f)", "Ours(Trans.)+Deeppose")
    lu_bd = _get_pdf_bdbr(ref, "Fig. 7(f)", "BPG+Deeppose", "Ours(Trans.)+Deeppose")
    ax.plot(xa, ya, "--o", ms=4.5, lw=1.5, color=COLORS["pdf_anchor"], alpha=0.85, label="BPG Anchor [Lu PDF]")
    ax.plot(xn, yn, "-s", ms=4.8, lw=1.9, color=COLORS["pdf_npp"], label=f"Lu et al. Trans. [PDF] ({_fmt_pct(lu_bd, 1)})")
    e_f: Dict[str, Any] = {"lu2024_paper_bdbr_pct": lu_bd}
    if inter_summary:
        dp = inter_summary["pose_estimation_coco2017"]["backbones"]["deeppose_res50"]["variants"]
        dp_rle = inter_summary["pose_estimation_coco2017"]["backbones"]["deeppose_res50_rle"]["variants"]
        x_ma, y_ma = _extract_points(dp["anchor"], "AP")
        x_zs, y_zs = _extract_points(dp["tscope_zeroshot"], "AP")
        x_tr, y_tr = _extract_points(dp["tscope_det_to_pose"], "AP")
        zs_bd = dp["tscope_zeroshot"]["bdbr_pchip_pct"]
        tr_bd = dp["tscope_det_to_pose"]["bdbr_pchip_pct"]
        rle_bd = dp_rle["tscope_det_to_pose"]["bdbr_pchip_pct"]
        ax.plot(x_ma, y_ma, ":^", ms=5.4, mfc="white", mew=1.3, lw=1.7, color=COLORS["meas_anchor"], label="BPG Anchor [COCO-KP]")
        ax.plot(x_zs, y_zs, "-.D", ms=4.8, lw=1.8, color=COLORS["tscope_zs"], label=f"T-SCOPE Zero-Shot ({_fmt_pct(zs_bd)})")
        ax.plot(x_tr, y_tr, "-*", ms=8.0, lw=2.3, color=COLORS["tscope_ft"], label=f"T-SCOPE Det→Pose ({_fmt_pct(tr_bd)})")
        _add_badge(ax, f"DeepPose-R50-RLE:\nDet→Pose = {rle_bd:+.2f}%", loc="upper left")
        e_f.update({
            "tscope_zs_bdbr_pchip_pct": zs_bd,
            "tscope_transfer_bdbr_pchip_pct": tr_bd,
            "tscope_rle_transfer_bdbr_pchip_pct": rle_bd,
        })
    _format_log_bpp_axis(ax, [0.12, 0.25, 0.5, 1.0])
    ax.set_xlim(0.10, 1.50)
    ax.set_ylim(0.25, 0.515)
    ax.set_title("(f) Det → Pose: DeepPose-R50 (COCO-KP)")
    ax.set_xlabel("Bitrate (bpp, log scale)")
    ax.set_ylabel("Keypoint AP")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=7.3)
    fig_meta["det_to_pose"] = e_f

    # Panel (g): Cls -> Det (FCOS, COCO 5k)
    ax = axes[1, 0]
    xa, ya = _get_pdf_curve(ref, "Fig. 7(g)", "BPG+FCOS")
    xn, yn = _get_pdf_curve(ref, "Fig. 7(g)", "Ours(Trans.)+FCOS")
    lu_bd = _get_pdf_bdbr(ref, "Fig. 7(g)", "BPG+FCOS", "Ours(Trans.)+FCOS")
    ax.plot(xa, ya, "--o", ms=4.5, lw=1.5, color=COLORS["pdf_anchor"], alpha=0.85, label="BPG Anchor [Lu PDF]")
    ax.plot(xn, yn, "-s", ms=4.8, lw=1.9, color=COLORS["pdf_npp"], label=f"Lu et al. Trans. [PDF] ({_fmt_pct(lu_bd, 1)})")
    e_g: Dict[str, Any] = {"lu2024_paper_bdbr_pct": lu_bd}
    if det_summary and "fcos" in det_summary.get("bpg", {}).get("backbones", {}):
        fcos_v = det_summary["bpg"]["backbones"]["fcos"]["variants"]
        x_ma, y_ma = _extract_points(fcos_v["anchor"], "mAP")
        x_zs, y_zs = _extract_points(fcos_v["tscope_zeroshot"], "mAP")
        x_tr, y_tr = _extract_points(fcos_v["tscope_cls_transfer"], "mAP")
        zs_bd = fcos_v["tscope_zeroshot"]["bdbr_map_pchip_pct"]
        tr_bd = fcos_v["tscope_cls_transfer"]["bdbr_map_pchip_pct"]
        ax.plot(x_ma, y_ma, ":^", ms=5.4, mfc="white", mew=1.3, lw=1.7, color=COLORS["meas_anchor"], label="BPG Anchor [Measured 5k]")
        ax.plot(x_zs, y_zs, "-.D", ms=4.8, lw=1.8, color=COLORS["tscope_zs"], label=f"T-SCOPE Zero-Shot ({_fmt_pct(zs_bd)})")
        ax.plot(x_tr, y_tr, "-*", ms=8.0, lw=2.3, color=COLORS["tscope_ft"], label=f"T-SCOPE Cls→Det ({_fmt_pct(tr_bd)})")
        e_g.update({"tscope_zs_bdbr_pchip_pct": zs_bd, "tscope_transfer_bdbr_pchip_pct": tr_bd})
    _format_log_bpp_axis(ax, [0.1, 0.2, 0.4, 0.8, 1.3])
    ax.set_xlim(0.09, 1.50)
    ax.set_ylim(0.18, 0.415)
    ax.set_title("(g) Cls → Det: FCOS (COCO 2017 val)")
    ax.set_xlabel("Bitrate (bpp, log scale)")
    ax.set_ylabel("COCO mAP@[0.50:0.95]")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=7.3)
    fig_meta["cls_to_det_fcos"] = e_g

    # Panel (h): Cls -> Seg (DeepLabv3 & PSPNet, VOC 2012 val)
    ax = axes[1, 1]
    xa, ya = _get_pdf_curve(ref, "Fig. 7(h)", "Base+DeepLabv3")
    xn, yn = _get_pdf_curve(ref, "Fig. 7(h)", "Ours(Trans.)+DeepLabv3")
    lu_bd = _get_pdf_bdbr(ref, "Fig. 7(h)", "Base+DeepLabv3", "Ours(Trans.)+DeepLabv3")
    ax.plot(xa, ya, "--o", ms=4.5, lw=1.5, color=COLORS["pdf_anchor"], alpha=0.85, label="BPG Anchor [Lu PDF, DeepLabv3]")
    ax.plot(xn, yn, "-s", ms=4.8, lw=1.9, color=COLORS["pdf_npp"], label=f"Lu et al. Trans. [PDF] ({_fmt_pct(lu_bd, 1)})")
    e_h: Dict[str, Any] = {"lu2024_paper_bdbr_pct": lu_bd}
    if inter_summary:
        dlv = inter_summary["semantic_segmentation_voc2012"]["backbones"]["deeplabv3_r50"]["variants"]
        psp = inter_summary["semantic_segmentation_voc2012"]["backbones"]["pspnet_r50_d8"]["variants"]
        x_ma, y_ma = _extract_points(dlv["anchor"], "mIoU")
        x_zs, y_zs = _extract_points(dlv["tscope_zeroshot"], "mIoU")
        x_d, y_d = _extract_points(dlv["tscope_cls_to_seg"], "mIoU")
        x_pa, y_pa = _extract_points(psp["anchor"], "mIoU")
        x_p, y_p = _extract_points(psp["tscope_cls_to_seg"], "mIoU")
        zs_bd = dlv["tscope_zeroshot"]["bdbr_pchip_pct"]
        d_bd = dlv["tscope_cls_to_seg"]["bdbr_pchip_pct"]
        p_bd = psp["tscope_cls_to_seg"]["bdbr_pchip_pct"]
        ax.plot(x_ma, y_ma, ":^", ms=5.2, mfc="white", mew=1.3, lw=1.7, color=COLORS["meas_anchor"], label="BPG Anchor DeepLabv3 [VOC]")
        ax.plot(x_zs, y_zs, "-.D", ms=4.6, lw=1.7, color=COLORS["tscope_zs"], label=f"T-SCOPE ZS DeepLabv3 ({_fmt_pct(zs_bd)})")
        ax.plot(x_d, y_d, "-*", ms=7.8, lw=2.3, color=COLORS["tscope_ft"], label=f"T-SCOPE Cls→Seg DeepLabv3 ({_fmt_pct(d_bd)})")
        ax.plot(x_pa, y_pa, ":v", ms=4.8, mfc="white", mew=1.2, lw=1.4, color=COLORS["v2_anchor"], alpha=0.85, label="BPG Anchor PSPNet [VOC]")
        ax.plot(x_p, y_p, "-P", ms=5.6, lw=2.1, color=COLORS["v2_ft"], label=f"T-SCOPE Cls→Seg PSPNet ({_fmt_pct(p_bd)})")
        e_h.update({
            "deeplabv3_zs_bdbr_pchip_pct": zs_bd,
            "deeplabv3_transfer_bdbr_pchip_pct": d_bd,
            "pspnet_transfer_bdbr_pchip_pct": p_bd,
        })
    _format_log_bpp_axis(ax, [0.06, 0.12, 0.25, 0.5, 1.0])
    ax.set_xlim(0.05, 1.60)
    ax.set_ylim(28.0, 82.0)
    ax.set_title("(h) Cls → Seg: DeepLabv3 & PSPNet (VOC 2012)")
    ax.set_xlabel("Bitrate (bpp, log scale)")
    ax.set_ylabel("Segmentation mIoU (%)")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=6.9)
    fig_meta["cls_to_seg"] = e_h

    # Panel (i): Cls -> Pose (DeepPose-R50, COCO Keypoints)
    ax = axes[1, 2]
    xa, ya = _get_pdf_curve(ref, "Fig. 7(i)", "BPG+Deeppose")
    xn, yn = _get_pdf_curve(ref, "Fig. 7(i)", "Ours(Trans.)+Deeppose")
    lu_bd = _get_pdf_bdbr(ref, "Fig. 7(i)", "BPG+Deeppose", "Ours(Trans.)+Deeppose")
    ax.plot(xa, ya, "--o", ms=4.5, lw=1.5, color=COLORS["pdf_anchor"], alpha=0.85, label="BPG Anchor [Lu PDF]")
    ax.plot(xn, yn, "-s", ms=4.8, lw=1.9, color=COLORS["pdf_npp"], label=f"Lu et al. Trans. [PDF] ({_fmt_pct(lu_bd, 1)})")
    e_i: Dict[str, Any] = {"lu2024_paper_bdbr_pct": lu_bd}
    if inter_summary:
        dp = inter_summary["pose_estimation_coco2017"]["backbones"]["deeppose_res50"]["variants"]
        dp_rle = inter_summary["pose_estimation_coco2017"]["backbones"]["deeppose_res50_rle"]["variants"]
        x_ma, y_ma = _extract_points(dp["anchor"], "AP")
        x_zs, y_zs = _extract_points(dp["tscope_zeroshot"], "AP")
        x_tr, y_tr = _extract_points(dp["tscope_cls_to_pose"], "AP")
        zs_bd = dp["tscope_zeroshot"]["bdbr_pchip_pct"]
        tr_bd = dp["tscope_cls_to_pose"]["bdbr_pchip_pct"]
        rle_bd = dp_rle["tscope_cls_to_pose"]["bdbr_pchip_pct"]
        ax.plot(x_ma, y_ma, ":^", ms=5.4, mfc="white", mew=1.3, lw=1.7, color=COLORS["meas_anchor"], label="BPG Anchor [COCO-KP]")
        ax.plot(x_zs, y_zs, "-.D", ms=4.8, lw=1.8, color=COLORS["tscope_zs"], label=f"T-SCOPE Zero-Shot ({_fmt_pct(zs_bd)})")
        ax.plot(x_tr, y_tr, "-*", ms=8.0, lw=2.3, color=COLORS["tscope_ft"], label=f"T-SCOPE Cls→Pose ({_fmt_pct(tr_bd)})")
        _add_badge(ax, f"DeepPose-R50-RLE:\nCls→Pose = {rle_bd:+.2f}%", loc="upper left")
        e_i.update({
            "tscope_zs_bdbr_pchip_pct": zs_bd,
            "tscope_transfer_bdbr_pchip_pct": tr_bd,
            "tscope_rle_transfer_bdbr_pchip_pct": rle_bd,
        })
    _format_log_bpp_axis(ax, [0.12, 0.25, 0.5, 1.0])
    ax.set_xlim(0.10, 1.50)
    ax.set_ylim(0.25, 0.515)
    ax.set_title("(i) Cls → Pose: DeepPose-R50 (COCO-KP)")
    ax.set_xlabel("Bitrate (bpp, log scale)")
    ax.set_ylabel("Keypoint AP")
    ax.legend(loc="lower right", frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=7.3)
    fig_meta["cls_to_pose"] = e_i

    fig.suptitle(
        "Inter-Task Zero-Shot Transfer on Real Bellard BPG (Mirroring Lu et al. 2024 Fig. 7d–i & Table IV)",
        fontsize=13.6,
        fontweight="bold",
        y=1.01,
    )
    fig.text(
        0.5,
        -0.015,
        "Note: Lu et al. did not specify segmentation/pose datasets in the PDF; T-SCOPE is evaluated transparently on Pascal VOC 2012 val (1,449 imgs) & COCO 2017 val Keypoints (2,346 imgs / 6,352 instances). All BDBRs computed vs. matched BPG anchors.",
        ha="center",
        fontsize=8.3,
        color="#475569",
        style="italic",
    )
    fig.tight_layout()
    out_p = output_dir / "inter_task_transfer.png"
    fig.savefig(out_p, dpi=dpi)
    plt.close(fig)
    return fig_meta


# ---------------------------------------------------------------------------
# Figure 6: Kodak 24-Image HVS Comparison (3 panels: MS-SSIM, LPIPS-VGG, PSNR)
# ---------------------------------------------------------------------------

def _plot_kodak_hvs_comparison(
    kodak_doc: Optional[Dict[str, Any]],
    output_dir: Path,
    dpi: int,
) -> Optional[Dict[str, Any]]:
    if not kodak_doc:
        return None

    qps = [str(q) for q in kodak_doc["qps"]]
    vars_d = kodak_doc["variants"]
    bdbr_d = kodak_doc["bdbr_vs_bpg_anchor"]
    lu_hvs = kodak_doc["lu2024_reference_hvs_bdbr_vs_bpg"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    specs = [
        ("ms_ssim", "ms_ssim", "MS-SSIM (↑ higher is better)", "MS-SSIM", "lower right",
         f"Lu et al. (2024) NPP\nMS-SSIM BDBR: +{lu_hvs['ms_ssim_pct']:.1f}%\n(FSIM: +{lu_hvs['fsim_pct']:.1f}%)", "upper left"),
        ("lpips_vgg", "one_minus_lpips_vgg", "LPIPS-VGG (↓ lower is better)", "LPIPS-VGG Distance", "upper right",
         f"Lu et al. (2024) NPP\nLPIPS BDBR: +{lu_hvs['lpips_pct']:.1f}%\n(BDBR on 1−LPIPS; negative = saving)", "lower left"),
        ("psnr_db", "psnr_db", "PSNR (↑ higher is better)", "PSNR (dB)", "lower right",
         "Pixel-level fidelity metric\n(Lu et al. Sec. IV.D.7 did not\ntabulate Kodak PSNR BDBR)", "upper left"),
    ]

    meta: Dict[str, Any] = {"lu2024_hvs_bdbr_pct": lu_hvs, "metrics": {}}

    for ax, (val_key, bd_key, title, ylabel, leg_loc, badge_txt, badge_loc) in zip(axes, specs):
        x_a, y_a = _sort_xy([vars_d["bpg_anchor"][q]["bpp"] for q in qps],
                            [vars_d["bpg_anchor"][q][val_key] for q in qps])
        x_z, y_z = _sort_xy([vars_d["tscope_zeroshot"][q]["bpp"] for q in qps],
                            [vars_d["tscope_zeroshot"][q][val_key] for q in qps])
        x_f, y_f = _sort_xy([vars_d["tscope_det_ft"][q]["bpp"] for q in qps],
                            [vars_d["tscope_det_ft"][q][val_key] for q in qps])

        zs_bd = bdbr_d["tscope_zeroshot"][bd_key]["bdbr_pchip_pct"]
        ft_bd = bdbr_d["tscope_det_ft"][bd_key]["bdbr_pchip_pct"]

        ax.plot(x_a, y_a, linestyle=":", marker="^", markersize=5.8, markerfacecolor="white",
                markeredgewidth=1.4, linewidth=1.9, color=COLORS["meas_anchor"], label="BPG Anchor [Measured]", zorder=4)
        ax.plot(x_z, y_z, linestyle="-.", marker="D", markersize=5.2, linewidth=2.0,
                color=COLORS["tscope_zs"], label=f"T-SCOPE Zero-Shot ({_fmt_pct(zs_bd, 2)})", zorder=5)
        ax.plot(x_f, y_f, linestyle="-", marker="*", markersize=8.2, linewidth=2.4,
                color=COLORS["tscope_ft"], label=f"T-SCOPE-Det (FT) ({_fmt_pct(ft_bd, 2)})", zorder=6)

        _add_badge(ax, badge_txt, loc=badge_loc)
        ax.set_title(title)
        ax.set_xlabel("Bitrate (bpp)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0.05, 1.12)
        ax.legend(loc=leg_loc, frameon=True, framealpha=0.94, edgecolor="#CBD5E1", fontsize=7.8)
        meta["metrics"][val_key] = {
            "tscope_zeroshot_bdbr_pchip_pct": zs_bd,
            "tscope_det_ft_bdbr_pchip_pct": ft_bd,
        }

    fig.suptitle(
        "Human Visual System (HVS) Perceptual Quality on Kodak (24 lossless PNGs, Real Bellard BPG m=8, QP ∈ {44..28})",
        fontsize=12.6,
        fontweight="bold",
        y=1.02,
    )
    fig.text(
        0.5,
        -0.025,
        "T-SCOPE-Det (FT) achieves +0.85% MS-SSIM overhead (10× lower than Lu et al.'s +8.8%) and −9.84% LPIPS-VGG BDBR (perceptual bitrate saving vs. Lu et al.'s +8.5%).",
        ha="center",
        fontsize=8.4,
        color="#475569",
        style="italic",
    )
    fig.tight_layout()
    out_p = output_dir / "kodak_hvs_comparison.png"
    fig.savefig(out_p, dpi=dpi)
    plt.close(fig)
    return meta


# ---------------------------------------------------------------------------
# Figure 7: Master Per-Backbone BDBR (%) Horizontal Grouped Bar Chart
# ---------------------------------------------------------------------------

def _build_master_rows(
    ref: Dict[str, Any],
    det_summary: Optional[Dict[str, Any]],
    cls_summary: Optional[Dict[str, Any]],
    inter_summary: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    def _add(group: str, label: str, lu: Optional[float], zs: Optional[float], ft: Optional[float]) -> None:
        rows.append({
            "group": group,
            "label": label,
            "lu2024_bdbr_pct": round(float(lu), 2) if lu is not None else None,
            "tscope_zs_bdbr_pct": round(float(zs), 2) if zs is not None else None,
            "tscope_ft_bdbr_pct": round(float(ft), 2) if ft is not None else None,
        })

    # 1. COCO Detection — BPG
    bpg_det = det_summary.get("bpg", {}).get("backbones", {}) if det_summary else {}
    for key, lbl, lu in [
        ("fcos", "COCO BPG — FCOS", -20.2),
        ("frcnn_v1", "COCO BPG — Faster R-CNN (v1)", -18.2),
        ("frcnn_v2", "COCO BPG — Faster R-CNN (v2)", -18.2),
        ("retinanet_v1", "COCO BPG — RetinaNet (v1)", -17.3),
    ]:
        v = bpg_det.get(key, {}).get("variants", {})
        _add("Detection (BPG)", lbl, lu,
             v.get("tscope_zeroshot", {}).get("bdbr_map_pchip_pct"),
             v.get("tscope_det_ft", {}).get("bdbr_map_pchip_pct"))

    # 2. COCO Detection — JPEG (Cross-Codec)
    jpeg_det = det_summary.get("jpeg", {}).get("backbones", {}) if det_summary else {}
    for key, lbl, lu in [
        ("fcos", "COCO JPEG — FCOS", -8.5),
        ("frcnn_v1", "COCO JPEG — Faster R-CNN (v1)", -10.0),
        ("frcnn_v2", "COCO JPEG — Faster R-CNN (v2)", -10.0),
    ]:
        v = jpeg_det.get(key, {}).get("variants", {})
        _add("Detection (JPEG)", lbl, lu,
             v.get("tscope_zeroshot", {}).get("bdbr_map_pchip_pct"),
             v.get("tscope_det_ft", {}).get("bdbr_map_pchip_pct"))

    # 3. ImageNet Classification — BPG
    bpg_cls = cls_summary.get("bpg", {}).get("backbones", {}) if cls_summary else {}
    for key, lbl, lu in [
        ("resnet50", "ImageNet BPG — ResNet50", -22.5),
        ("swin_t", "ImageNet BPG — Swin-T", -19.6),
        ("vit_b_16", "ImageNet BPG — ViT-B/16", -16.2),
    ]:
        v = bpg_cls.get(key, {}).get("variants", {})
        _add("Classification (BPG)", lbl, lu,
             v.get("tscope_zeroshot", {}).get("bdbr_top1_pchip_pct"),
             v.get("tscope_cls_ft", {}).get("bdbr_top1_pchip_pct"))

    # 4. ImageNet Classification — VVC (Cross-Codec)
    vvc_cls = cls_summary.get("vvc", {}).get("backbones", {}) if cls_summary else {}
    for key, lbl, lu in [
        ("resnet50", "ImageNet VVC — ResNet50", -15.6),
        ("resnest50d", "ImageNet VVC — ResNeSt50", -12.9),
    ]:
        v = vvc_cls.get(key, {}).get("variants", {})
        _add("Classification (VVC)", lbl, lu,
             v.get("tscope_zeroshot", {}).get("bdbr_top1_pchip_pct"),
             v.get("tscope_cls_ft", {}).get("bdbr_top1_pchip_pct"))

    # 5. Inter-Task Transfer — BPG (Table IV / Fig. 7d-i)
    d2c = inter_summary.get("det_to_cls_imagenet", {}).get("backbones", {}).get("resnet50", {}).get("variants", {}) if inter_summary else {}
    seg_psp = inter_summary.get("semantic_segmentation_voc2012", {}).get("backbones", {}).get("pspnet_r50_d8", {}).get("variants", {}) if inter_summary else {}
    seg_dlv = inter_summary.get("semantic_segmentation_voc2012", {}).get("backbones", {}).get("deeplabv3_r50", {}).get("variants", {}) if inter_summary else {}
    pose_l1 = inter_summary.get("pose_estimation_coco2017", {}).get("backbones", {}).get("deeppose_res50", {}).get("variants", {}) if inter_summary else {}
    c2d = bpg_det.get("fcos", {}).get("variants", {})

    _add("Inter-Task (BPG)", "Inter-Task BPG — Det→Cls (ResNet50)", -21.7,
         d2c.get("tscope_zeroshot", {}).get("bdbr_pchip_pct"),
         d2c.get("tscope_det_to_cls", {}).get("bdbr_pchip_pct"))
    _add("Inter-Task (BPG)", "Inter-Task BPG — Det→Seg (PSPNet)", -12.3,
         seg_psp.get("tscope_zeroshot", {}).get("bdbr_pchip_pct"),
         seg_psp.get("tscope_det_to_seg", {}).get("bdbr_pchip_pct"))
    _add("Inter-Task (BPG)", "Inter-Task BPG — Det→Seg (DeepLabv3)", -12.3,
         seg_dlv.get("tscope_zeroshot", {}).get("bdbr_pchip_pct"),
         seg_dlv.get("tscope_det_to_seg", {}).get("bdbr_pchip_pct"))
    _add("Inter-Task (BPG)", "Inter-Task BPG — Det→Pose (DeepPose-R50)", -25.6,
         pose_l1.get("tscope_zeroshot", {}).get("bdbr_pchip_pct"),
         pose_l1.get("tscope_det_to_pose", {}).get("bdbr_pchip_pct"))
    _add("Inter-Task (BPG)", "Inter-Task BPG — Cls→Det (FCOS)", -13.9,
         c2d.get("tscope_zeroshot", {}).get("bdbr_map_pchip_pct"),
         c2d.get("tscope_cls_transfer", {}).get("bdbr_map_pchip_pct"))
    _add("Inter-Task (BPG)", "Inter-Task BPG — Cls→Seg (DeepLabv3)", -12.6,
         seg_dlv.get("tscope_zeroshot", {}).get("bdbr_pchip_pct"),
         seg_dlv.get("tscope_cls_to_seg", {}).get("bdbr_pchip_pct"))
    _add("Inter-Task (BPG)", "Inter-Task BPG — Cls→Seg (PSPNet)", -12.6,
         seg_psp.get("tscope_zeroshot", {}).get("bdbr_pchip_pct"),
         seg_psp.get("tscope_cls_to_seg", {}).get("bdbr_pchip_pct"))
    _add("Inter-Task (BPG)", "Inter-Task BPG — Cls→Pose (DeepPose-R50)", -14.4,
         pose_l1.get("tscope_zeroshot", {}).get("bdbr_pchip_pct"),
         pose_l1.get("tscope_cls_to_pose", {}).get("bdbr_pchip_pct"))

    return rows


def _plot_master_bdbr_summary(
    rows: List[Dict[str, Any]],
    output_dir: Path,
    dpi: int,
) -> Dict[str, Any]:
    has_zs = any(r["tscope_zs_bdbr_pct"] is not None for r in rows)
    has_ft = any(r["tscope_ft_bdbr_pct"] is not None for r in rows)

    series_defs = [
        ("lu2024_bdbr_pct", "Lu et al. (2024) NPP / Trans. [PDF, 9.42M]", COLORS["pdf_npp"]),
    ]
    if has_zs:
        series_defs.append(("tscope_zs_bdbr_pct", "T-SCOPE Zero-Shot (v3, 6.11M)", COLORS["tscope_zs"]))
    if has_ft:
        series_defs.append(("tscope_ft_bdbr_pct", "T-SCOPE Fine-Tuned / Transfer (6.11M)", COLORS["tscope_ft"]))

    # Compute y-positions with extra vertical spacing between benchmark groups
    y_coords: List[float] = []
    dividers: List[float] = []
    curr_y = 0.0
    prev_group = None
    for row in rows:
        if prev_group is not None and row["group"] != prev_group:
            dividers.append(curr_y - 0.12)
            curr_y += 0.55
        y_coords.append(curr_y)
        curr_y += 1.0
        prev_group = row["group"]

    y_arr = np.asarray(y_coords, dtype=np.float64)
    n_series = len(series_defs)
    bar_h = min(0.25, 0.76 / max(1, n_series))

    fig_h = max(9.0, 0.54 * len(rows) + 2.6)
    fig, ax = plt.subplots(figsize=(13.8, fig_h))

    all_vals = [r[f] for r in rows for f, _, _ in series_defs if r[f] is not None]
    x_min = min(-50.5, min(all_vals) - 8.5) if all_vals else -52.0
    x_max = max(14.5, max(all_vals) + 7.5) if all_vals else 14.0

    # Shaded saving zone (< 0%)
    ax.axvspan(x_min, 0.0, facecolor=COLORS["green_bg"], alpha=0.55, zorder=0)
    ax.axvline(0.0, color="#0F172A", linewidth=1.1, zorder=4)

    for dy in dividers:
        ax.axhline(dy, color="#CBD5E1", linewidth=0.9, linestyle="-", zorder=1)

    for s_idx, (field, label, color) in enumerate(series_defs):
        offsets = y_arr + (s_idx - (n_series - 1) / 2.0) * bar_h
        vals = [r[field] for r in rows]
        widths = [v if v is not None else 0.0 for v in vals]
        digits = 1 if field == "lu2024_bdbr_pct" else 2
        bars = ax.barh(
            offsets,
            widths,
            height=bar_h * 0.88,
            label=label,
            color=color,
            edgecolor="#0F172A",
            linewidth=0.45,
            zorder=3,
        )
        for bar, raw_v in zip(bars, vals):
            if raw_v is None:
                continue
            y_c = bar.get_y() + bar.get_height() / 2.0
            if raw_v < 0:
                ax.text(raw_v - 0.55, y_c, f"{raw_v:.{digits}f}%", ha="right", va="center",
                        fontsize=7.2, fontweight="bold", color="#0F172A")
            else:
                ax.text(raw_v + 0.55, y_c, f"+{raw_v:.{digits}f}%", ha="left", va="center",
                        fontsize=7.2, fontweight="bold", color="#92400E")

    ax.invert_yaxis()
    ax.set_yticks(y_arr)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=8.8, fontweight="normal")
    ax.set_xlim(x_min, x_max)
    ax.set_xlabel("BD-Rate / BDBR (%)  [← More Negative = Larger Bitrate Saving vs. Matched Codec Anchor]", fontsize=10.2)
    fig.suptitle(
        "Master Per-Backbone BD-Rate (%) Comparison: T-SCOPE (6.11M) vs. Lu et al. (IEEE TCSVT 2024, 9.42M)",
        fontsize=12.8,
        fontweight="bold",
        y=0.985,
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.036),
        ncol=n_series,
        frameon=True,
        framealpha=0.95,
        edgecolor="#CBD5E1",
        fontsize=8.6,
    )
    ax.grid(axis="x", alpha=0.30, linestyle="--")
    ax.grid(axis="y", visible=False)

    fig.text(
        0.5,
        0.006,
        "T-SCOPE BDBR values use JCTVC-E137 PCHIP vs. each benchmark's matched real-codec anchor (BPG m=8, JPEG libjpeg-turbo, VVenC v1.12.1). Lu et al. values are paper-reported Tables II–IV & Sec. IV.C.3.",
        ha="center",
        fontsize=8.1,
        color="#475569",
        style="italic",
    )
    fig.tight_layout(rect=[0.0, 0.022, 1.0, 0.945])
    out_p = output_dir / "master_bdbr_summary.png"
    fig.savefig(out_p, dpi=dpi)
    plt.close(fig)

    return {
        "num_benchmarks": len(rows),
        "series_plotted": [lbl for _, lbl, _ in series_defs],
    }


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def generate_all_plots(
    ref_path: Path,
    results_dir: Path,
    output_dir: Path,
    dpi: int = 300,
) -> Dict[str, Any]:
    """Generates all 7 publication-grade 300-DPI PNG figures and plot_manifest.json."""
    _configure_matplotlib()
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)

    det_summary = _load_json_if_exists(results_dir / "detection" / "coco_detection_summary.json")
    kodak_doc = _load_json_if_exists(results_dir / "detection" / "kodak_hvs_and_complexity.json")
    cls_summary = _load_json_if_exists(results_dir / "classification" / "imagenet_classification_summary.json")
    inter_summary = _load_json_if_exists(results_dir / "inter_task" / "inter_task_summary.json")

    def _rel(p: Path) -> str:
        try:
            return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            return p.name

    manifest: Dict[str, Any] = {
        "reference_json": _rel(ref_path),
        "results_dir": _rel(results_dir),
        "output_dir": _rel(output_dir),
        "dpi": dpi,
        "figures": {},
        "bdbr_summary": [],
    }

    manifest["figures"]["coco_bpg_detection.png"] = _plot_coco_bpg_detection(ref, det_summary, output_dir, dpi)
    manifest["figures"]["coco_jpeg_detection.png"] = _plot_coco_jpeg_detection(ref, det_summary, output_dir, dpi)
    manifest["figures"]["imagenet_bpg_classification.png"] = _plot_imagenet_bpg_classification(ref, cls_summary, output_dir, dpi)
    manifest["figures"]["imagenet_vvc_classification.png"] = _plot_imagenet_vvc_classification(ref, cls_summary, output_dir, dpi)
    manifest["figures"]["inter_task_transfer.png"] = _plot_inter_task_transfer(ref, det_summary, inter_summary, output_dir, dpi)

    kodak_meta = _plot_kodak_hvs_comparison(kodak_doc, output_dir, dpi)
    if kodak_meta is not None:
        manifest["figures"]["kodak_hvs_comparison.png"] = kodak_meta

    summary_rows = _build_master_rows(ref, det_summary, cls_summary, inter_summary)
    manifest["bdbr_summary"] = summary_rows
    manifest["figures"]["master_bdbr_summary.png"] = _plot_master_bdbr_summary(summary_rows, output_dir, dpi)

    (output_dir / "plot_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate 300-DPI RD curve and BDBR comparison plots for T-SCOPE vs Lu et al. (2024)."
    )
    parser.add_argument(
        "--reference-json",
        type=Path,
        default=REPO_ROOT / "data" / "lu2024_reference.json",
        help="Path to Lu et al. (2024) structured reference JSON.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results",
        help="Directory containing completed T-SCOPE experiment JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "assets" / "curves",
        help="Output directory for generated 300-DPI PNG figures.",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Output DPI (default: 300).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manifest = generate_all_plots(
        ref_path=args.reference_json,
        results_dir=args.results_dir,
        output_dir=args.output_dir,
        dpi=args.dpi,
    )
    print(f"Generated {len(manifest['figures'])} figures in {args.output_dir}:")
    for fname in manifest["figures"]:
        print(f"  - {fname}")


if __name__ == "__main__":
    main()
