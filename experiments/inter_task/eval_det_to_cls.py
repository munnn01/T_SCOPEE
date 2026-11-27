#!/usr/bin/env python3
"""
Inter-Task Transfer: Detection -> Image Classification (Table IV & Fig. 7d)
Evaluates T-SCOPE-Det (FT) (`/content/ckpts/tscope_det_bpg_ft.pt`) on the exact
same ImageNet-1k 10,000-image val split (`val_1k_npc10_s42_r256_c224`, 10/cls,
1,000 classes, seed=42), real Bellard BPG (`m=8`, 4:2:0, 8-bit, QP in {44..28}),
and pure FP32+TF32 ResNet50 (+ Swin-T & ViT-B/16 bonus cross-backbone) protocol.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torchvision.models as tvm

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from inter_task_utils import (
    bpg_encode_decode_array,
    compute_bd_metrics,
    load_tscope_model,
    tscope_preprocess_array_fp32,
)


def compute_psnr_array(orig_u8: np.ndarray, dec_u8: np.ndarray) -> float:
    diff = orig_u8.astype(np.float64) - dec_u8.astype(np.float64)
    mse = np.mean(diff * diff, axis=(1, 2, 3))
    psnrs = np.where(mse > 1e-12, 10.0 * np.log10((255.0 ** 2) / np.maximum(mse, 1e-12)), 100.0)
    return float(np.mean(psnrs))


def load_cls_backbones(names: List[str], device: torch.device) -> Dict[str, torch.nn.Module]:
    models: Dict[str, torch.nn.Module] = {}
    for name in names:
        if name == "resnet50":
            m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1)
        elif name == "swin_t":
            m = tvm.swin_t(weights=tvm.Swin_T_Weights.IMAGENET1K_V1)
        elif name == "vit_b_16":
            m = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1)
        else:
            raise ValueError(f"Unsupported backbone: {name}")
        m.to(device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models[name] = m
    return models


@torch.no_grad()
def evaluate_cls_fp32(
    backbones: Dict[str, torch.nn.Module],
    imgs_u8: np.ndarray,
    labels_np: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, Dict[str, Any]]:
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    n = len(imgs_u8)
    labels_t = torch.from_numpy(labels_np).to(device)
    results: Dict[str, Dict[str, Any]] = {}
    for name, model in backbones.items():
        c1 = 0
        c5 = 0
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            x = (
                torch.from_numpy(imgs_u8[start:end])
                .permute(0, 3, 1, 2)
                .to(device=device, dtype=torch.float32)
                / 255.0
            )
            x = (x - mean) / std
            logits = model(x)
            y = labels_t[start:end]
            pred5 = logits.topk(5, dim=1).indices
            c1 += int((pred5[:, 0] == y).sum().item())
            c5 += int((pred5 == y.unsqueeze(1)).any(dim=1).sum().item())
        results[name] = {
            "top1_acc": round(100.0 * c1 / n, 4),
            "top5_acc": round(100.0 * c5 / n, 4),
            "correct1": c1,
            "correct5": c5,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Det -> Cls Inter-Task Transfer (ImageNet-1k 10k val)")
    parser.add_argument("--ckpt", default="/content/ckpts/tscope_det_bpg_ft.pt")
    parser.add_argument("--cache_prefix", default="/content/imagenet_data/eval_cache/val_1k_npc10_s42_r256_c224")
    parser.add_argument("--anchor_json", default="/content/tscope_cls/results/imagenet_bpg_anchor.json")
    parser.add_argument("--qps", nargs="+", type=int, default=[44, 41, 37, 34, 31, 28])
    parser.add_argument("--backbones", nargs="+", default=["resnet50", "swin_t", "vit_b_16"])
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--preproc_batch_size", type=int, default=128)
    parser.add_argument("--output_json", default="/content/tscope_inter_task/results/det_to_cls_imagenet_bpg.json")
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = args.workers if args.workers > 0 else max(1, os.cpu_count() or 8)

    imgs = np.load(f"{args.cache_prefix}_imgs.npy")
    lbls = np.load(f"{args.cache_prefix}_lbls.npy")
    meta_path = Path(f"{args.cache_prefix}_meta.json")
    data_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    n, h, w, _ = imgs.shape
    print(f"[DATA] Loaded ImageNet val cache: shape={imgs.shape}, labels={lbls.shape}", flush=True)

    backbones = load_cls_backbones(args.backbones, device)
    tscope_model = load_tscope_model(args.ckpt, device)
    print(f"[MODEL] Loaded T-SCOPE-Det FT from {args.ckpt}", flush=True)

    clean_ref = evaluate_cls_fp32(backbones, imgs, lbls, device, batch_size=args.batch_size)
    for bname, bm in clean_ref.items():
        print(f"  [CLEAN VERIFY] {bname:10s}: Top-1={bm['top1_acc']:.2f}%, Top-5={bm['top5_acc']:.2f}%", flush=True)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        per_qp = payload.get("per_qp", {})
    else:
        payload = {}
        per_qp = {}

    anchor_doc = json.loads(Path(args.anchor_json).read_text(encoding="utf-8"))

    t_start = time.perf_counter()
    for qp in args.qps:
        qk = str(qp)
        if qk in per_qp and all(b in per_qp[qk].get("backbones", {}) for b in args.backbones):
            print(f"[SKIP] Det->Cls QP={qp} already done.", flush=True)
            continue

        t0 = time.perf_counter()
        imgs_pre, pre_stats = tscope_preprocess_array_fp32(
            tscope_model, imgs, float(qp), device, batch_size=args.preproc_batch_size, family_id=0
        )
        t_c0 = time.perf_counter()
        dec_imgs, byte_sizes = bpg_encode_decode_array(imgs_pre, qp=qp, m_level=8, max_workers=workers)
        codec_dt = time.perf_counter() - t_c0

        total_bytes = int(np.sum(byte_sizes))
        total_pixels = int(n * h * w)
        bpp_arr = byte_sizes.astype(np.float64) * 8.0 / float(h * w)
        mean_bpp = float(total_bytes * 8.0 / total_pixels)
        psnr_db = compute_psnr_array(imgs, dec_imgs)

        t_e0 = time.perf_counter()
        bb_res = evaluate_cls_fp32(backbones, dec_imgs, lbls, device, batch_size=args.batch_size)
        eval_dt = time.perf_counter() - t_e0
        tot_dt = time.perf_counter() - t0

        per_qp[qk] = {
            "qp": int(qp),
            "bpp": round(mean_bpp, 6),
            "bpp_std": round(float(np.std(bpp_arr)), 6),
            "bpp_median": round(float(np.median(bpp_arr)), 6),
            "total_bytes": total_bytes,
            "total_pixels": total_pixels,
            "psnr_vs_orig_db": round(psnr_db, 4),
            "codec_wall_s": round(codec_dt, 2),
            "eval_wall_s": round(eval_dt, 2),
            "total_wall_s": round(tot_dt, 2),
            "preprocess_stats": pre_stats,
            "backbones": bb_res,
        }
        bb_str = " | ".join(f"{k}: {v['top1_acc']:.2f}% (T5 {v['top5_acc']:.2f}%)" for k, v in bb_res.items())
        print(
            f"[BPG | Det->Cls | QP={qp:2d}] bpp={mean_bpp:.4f} | PSNR={psnr_db:.2f}dB | {bb_str} | {tot_dt:.1f}s",
            flush=True,
        )

        bdbr_summary: Dict[str, Any] = {}
        anc_per_qp = anchor_doc.get("per_qp", {})
        for bname in args.backbones:
            anc_r = [anc_per_qp[str(q)]["bpp"] for q in args.qps if str(q) in anc_per_qp]
            anc_t1 = [anc_per_qp[str(q)]["backbones"][bname]["top1_acc"] for q in args.qps if str(q) in anc_per_qp]
            anc_t5 = [anc_per_qp[str(q)]["backbones"][bname]["top5_acc"] for q in args.qps if str(q) in anc_per_qp]
            tst_r = [per_qp[str(q)]["bpp"] for q in args.qps if str(q) in per_qp]
            tst_t1 = [per_qp[str(q)]["backbones"][bname]["top1_acc"] for q in args.qps if str(q) in per_qp]
            tst_t5 = [per_qp[str(q)]["backbones"][bname]["top5_acc"] for q in args.qps if str(q) in per_qp]
            bdbr_summary[bname] = {
                "top1": compute_bd_metrics(anc_r, anc_t1, tst_r, tst_t1),
                "top5": compute_bd_metrics(anc_r, anc_t5, tst_r, tst_t5),
            }

        payload = {
            "schema_version": 1,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "task": "inter_task_det_to_cls",
            "codec": "bpg",
            "codec_config": {"tool": "bpgenc/bpgdec (Bellard libbpg, x265)", "m_level": 8, "chroma": "420", "bit_depth": 8},
            "variant": "tscope_det_to_cls",
            "checkpoint": str(args.ckpt),
            "anchor_reference": str(args.anchor_json),
            "hardware": {
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
                "cpu_count": os.cpu_count(),
                "codec_workers": workers,
                "precision": "FP32 (TF32 enabled)",
            },
            "dataset": data_meta,
            "qps": [int(q) for q in args.qps],
            "backbones": list(args.backbones),
            "clean_uncompressed": clean_ref,
            "per_qp": per_qp,
            "bdbr_vs_bpg_anchor": bdbr_summary,
            "lu2024_reference": {
                "paper_table_iv_det_to_cls_resnet50_bdbr_pct": -21.7,
                "vector_fig7d_poly3_bdbr_pct": -27.01,
                "vector_fig7d_pchip_bdbr_pct": -26.41,
            },
            "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Det -> Cls BDBR vs BPG Anchor ===", flush=True)
    for bname, bd in payload.get("bdbr_vs_bpg_anchor", {}).items():
        t1 = bd["top1"]
        t5 = bd["top5"]
        print(
            f"  {bname:10s} | Top-1 BDBR: PCHIP={t1['bdbr_pchip_pct']}%  Poly3={t1['bdbr_poly3_pct']}%  "
            f"BD-Top1={t1['bd_metric_pchip']} | Top-5 PCHIP={t5['bdbr_pchip_pct']}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
