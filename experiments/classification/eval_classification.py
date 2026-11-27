"""
Real ImageNet ILSVRC2012 Classification Evaluation across BPG and VVC (VVenC):
  - Evaluates Anchor (raw codec), T-SCOPE v3 Zero-Shot, and T-SCOPE-Cls (FT)
  - Backbones:
      * BPG (`QP in {44, 41, 37, 34, 31, 28}`): ResNet50, Swin-T, ViT-B/16
      * VVC (`QP in {43, 40, 37, 32, 28}`): ResNet50, ResNeSt50 (`resnest50d`)
  - Exact deterministic class-stratified sampling across ALL 1,000 classes (`seed=42`,
    or full 50/class = 50,000 when `--num_per_class 50`).
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import timm
import torch
import torchvision.models as tvm
import torchvision.transforms.functional as TF
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from codec_utils import (
    bpg_encode_decode_batch,
    compute_psnr_batch,
    load_tscope_model,
    preprocess_tscope_images,
    vvc_encode_decode_batch,
)


def build_or_load_eval_cache(
    manifest_path: str,
    num_per_class: int,
    seed: int,
    cache_dir: str,
    resize_short: int = 256,
    crop_size: int = 224,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    tag = f"val_1k_npc{num_per_class}_s{seed}_r{resize_short}_c{crop_size}"
    imgs_npy = cdir / f"{tag}_imgs.npy"
    lbls_npy = cdir / f"{tag}_lbls.npy"
    meta_json = cdir / f"{tag}_meta.json"

    if imgs_npy.is_file() and lbls_npy.is_file() and meta_json.is_file():
        print(f"Loading cached eval array: {imgs_npy}", flush=True)
        return (
            np.load(str(imgs_npy)),
            np.load(str(lbls_npy)),
            json.loads(meta_json.read_text(encoding="utf-8")),
        )

    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    by_cls: Dict[int, List[str]] = defaultdict(list)
    for item in manifest["items"]:
        by_cls[int(item["label"])].append(item["path"])

    rng = random.Random(seed)
    selected: List[Tuple[str, int]] = []
    for cls_idx in sorted(by_cls.keys()):
        paths = sorted(by_cls[cls_idx])
        if num_per_class < len(paths):
            rng.shuffle(paths)
            paths = paths[:num_per_class]
        selected.extend((p, cls_idx) for p in paths)

    print(
        f"Preparing eval cache: {len(selected)} images across {len(by_cls)} classes "
        f"(num_per_class={num_per_class}, seed={seed})...",
        flush=True,
    )

    def _load_one(args_tuple: Tuple[int, str]) -> Tuple[int, np.ndarray]:
        idx, path = args_tuple
        with Image.open(path) as im:
            im = im.convert("RGB")
            im = TF.resize(im, resize_short, interpolation=TF.InterpolationMode.BILINEAR)
            im = TF.center_crop(im, [crop_size, crop_size])
            return idx, np.asarray(im, dtype=np.uint8)

    n = len(selected)
    imgs = np.empty((n, crop_size, crop_size, 3), dtype=np.uint8)
    lbls = np.array([c for _, c in selected], dtype=np.int64)
    workers = min(16, max(4, os.cpu_count() or 4))
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, arr in ex.map(_load_one, [(i, p) for i, (p, _) in enumerate(selected)]):
            imgs[idx] = arr
    dt = time.perf_counter() - t0
    print(f"Loaded & resized {n} images in {dt:.1f}s ({n/max(dt,1e-6):.0f} img/s)", flush=True)

    meta = {
        "manifest_source": manifest.get("source", "unknown"),
        "num_images": int(n),
        "num_classes": int(len(set(lbls.tolist()))),
        "num_per_class_requested": int(num_per_class),
        "seed": int(seed),
        "sampling_method": (
            "full_imagenet_val"
            if n >= 50000
            else f"deterministic_class_stratified_{num_per_class}_per_class_1000_classes_seed{seed}"
        ),
        "preprocessing": f"Resize({resize_short}, bilinear) + CenterCrop({crop_size}) before codec",
        "image_shape": [crop_size, crop_size, 3],
    }
    np.save(str(imgs_npy), imgs)
    np.save(str(lbls_npy), lbls)
    meta_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return imgs, lbls, meta


def load_backbones(names: List[str], device: torch.device) -> Dict[str, torch.nn.Module]:
    models: Dict[str, torch.nn.Module] = {}
    for name in names:
        if name == "resnet50":
            m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1)
        elif name == "swin_t":
            m = tvm.swin_t(weights=tvm.Swin_T_Weights.IMAGENET1K_V1)
        elif name == "vit_b_16":
            m = tvm.vit_b_16(weights=tvm.ViT_B_16_Weights.IMAGENET1K_V1)
        elif name == "resnest50d":
            m = timm.create_model("resnest50d", pretrained=True)
        else:
            raise ValueError(f"Unsupported backbone: {name}")
        models[name] = m.to(device).eval()
    return models


@torch.no_grad()
def evaluate_backbones_fp32(
    backbones: Dict[str, torch.nn.Module],
    imgs_uint8: np.ndarray,
    labels_np: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, Dict[str, float]]:
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    n = len(imgs_uint8)
    labels_t = torch.from_numpy(labels_np).to(device)

    results: Dict[str, Dict[str, float]] = {}
    for name, model in backbones.items():
        correct1 = 0
        correct5 = 0
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            x = (
                torch.from_numpy(imgs_uint8[start:end])
                .permute(0, 3, 1, 2)
                .to(device=device, dtype=torch.float32)
                / 255.0
            )
            x = (x - mean) / std
            logits = model(x)
            y = labels_t[start:end]
            pred5 = logits.topk(5, dim=1).indices
            correct1 += int((pred5[:, 0] == y).sum().item())
            correct5 += int((pred5 == y.unsqueeze(1)).any(dim=1).sum().item())
        results[name] = {
            "top1_acc": round(100.0 * correct1 / n, 4),
            "top5_acc": round(100.0 * correct5 / n, 4),
            "correct1": correct1,
            "correct5": correct5,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--codec", required=True, choices=["bpg", "vvc"])
    parser.add_argument("--variant", required=True, choices=["anchor", "tscope_zeroshot", "tscope_cls_ft"])
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--manifest", default="/content/imagenet_data/val_manifest.json")
    parser.add_argument("--cache_dir", default="/content/imagenet_data/eval_cache")
    parser.add_argument("--num_per_class", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--qps", nargs="+", type=int, required=True)
    parser.add_argument("--backbones", nargs="+", required=True)
    parser.add_argument("--vvc_preset", default="faster")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--preproc_batch_size", type=int, default=128)
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = args.workers if args.workers > 0 else max(1, os.cpu_count() or 4)

    imgs, lbls, data_meta = build_or_load_eval_cache(
        args.manifest, args.num_per_class, args.seed, args.cache_dir
    )
    h, w = imgs.shape[1], imgs.shape[2]
    n = len(imgs)

    backbones = load_backbones(args.backbones, device)

    tscope_model = None
    if args.variant != "anchor":
        assert args.ckpt and Path(args.ckpt).is_file(), f"Missing checkpoint: {args.ckpt}"
        tscope_model = load_tscope_model(args.ckpt, device)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if out_path.is_file():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        per_qp = payload.get("per_qp", {})
    else:
        payload = {}
        per_qp = {}

    clean_ref = payload.get("clean_uncompressed")
    if clean_ref is None:
        print("Evaluating uncompressed clean reference across backbones...", flush=True)
        clean_ref = evaluate_backbones_fp32(backbones, imgs, lbls, device, batch_size=args.batch_size)
        for bname, bm in clean_ref.items():
            print(f"  [CLEAN] {bname:12s}: Top-1={bm['top1_acc']:.2f}%, Top-5={bm['top5_acc']:.2f}%", flush=True)

    t_run_start = time.perf_counter()
    for qp in args.qps:
        qp_key = str(qp)
        if qp_key in per_qp and all(b in per_qp[qp_key].get("backbones", {}) for b in args.backbones):
            print(f"[SKIP] {args.codec}/{args.variant} QP={qp} already completed.", flush=True)
            continue

        t0 = time.perf_counter()
        if tscope_model is not None:
            imgs_in, pre_stats = preprocess_tscope_images(
                tscope_model, imgs, float(qp), device, batch_size=args.preproc_batch_size, family_id=0
            )
        else:
            imgs_in = imgs
            pre_stats = {}

        t_codec0 = time.perf_counter()
        if args.codec == "bpg":
            dec_imgs, byte_sizes = bpg_encode_decode_batch(imgs_in, qp, num_workers=workers)
        else:
            dec_imgs, byte_sizes = vvc_encode_decode_batch(
                imgs_in, qp, num_workers=workers, preset=args.vvc_preset
            )
        codec_dt = time.perf_counter() - t_codec0

        total_bits = int(np.sum(byte_sizes)) * 8
        total_pixels = int(n * h * w)
        bpp_arr = byte_sizes.astype(np.float64) * 8.0 / float(h * w)
        mean_bpp = float(total_bits / total_pixels)
        psnr_vs_orig = compute_psnr_batch(imgs, dec_imgs)

        t_eval0 = time.perf_counter()
        bb_res = evaluate_backbones_fp32(backbones, dec_imgs, lbls, device, batch_size=args.batch_size)
        eval_dt = time.perf_counter() - t_eval0
        tot_dt = time.perf_counter() - t0

        per_qp[qp_key] = {
            "qp": int(qp),
            "bpp": round(mean_bpp, 6),
            "bpp_std": round(float(np.std(bpp_arr)), 6),
            "bpp_median": round(float(np.median(bpp_arr)), 6),
            "total_bytes": int(np.sum(byte_sizes)),
            "total_pixels": total_pixels,
            "psnr_vs_orig_db": round(psnr_vs_orig, 4),
            "codec_wall_s": round(codec_dt, 2),
            "eval_wall_s": round(eval_dt, 2),
            "total_wall_s": round(tot_dt, 2),
            "preprocess_stats": pre_stats,
            "backbones": bb_res,
        }

        bb_str = " | ".join(f"{k}: {v['top1_acc']:.2f}% (T5 {v['top5_acc']:.2f}%)" for k, v in bb_res.items())
        print(
            f"[{args.codec.upper()} | {args.variant:15s} | QP={qp:2d}] "
            f"bpp={mean_bpp:.4f} | PSNR={psnr_vs_orig:.2f}dB | {bb_str} | {tot_dt:.1f}s",
            flush=True,
        )

        payload = {
            "schema_version": 1,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "codec": args.codec,
            "codec_config": (
                {"tool": "bpgenc/bpgdec (Bellard libbpg)", "chroma": "420", "bit_depth": 8}
                if args.codec == "bpg"
                else {"tool": "vvencapp/vvdecapp (Fraunhofer HHI)", "chroma": "yuv420", "preset": args.vvc_preset, "qpa": 0, "internal_bitdepth": 8}
            ),
            "variant": args.variant,
            "checkpoint": args.ckpt if args.variant != "anchor" else None,
            "hardware": {
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
                "cpu_count": os.cpu_count(),
                "codec_workers": workers,
            },
            "dataset": data_meta,
            "qps": [int(q) for q in args.qps],
            "backbones": list(args.backbones),
            "clean_uncompressed": clean_ref,
            "per_qp": per_qp,
            "total_elapsed_s": round(time.perf_counter() - t_run_start, 2),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Finished {args.codec}/{args.variant} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
