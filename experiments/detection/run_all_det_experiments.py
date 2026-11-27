#!/usr/bin/env python3
"""
Master orchestrator for the complete Detection + Inter-Task (Cls->Det) + Kodak HVS + Complexity suite
on Colab A100 (`tscope-cls-a100`).
Supports `--bpg_m_level` and `--phase` for clean reproducible runs matching our exact A100 results.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tarfile
import time
from pathlib import Path


ROOT = Path("/content/tscope_det")
RES_DIR = Path("/content/results")
CKPT_DIR = Path("/content/ckpts")
RES_DIR.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)


def run_step(title: str, cmd: list[str]) -> None:
    print(f"\n{'='*76}\n[PIPELINE] {title}\n{'='*76}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, check=True)
    print(f"[PIPELINE] Finished '{title}' in {(time.perf_counter() - t0)/60.0:.2f} min", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bpg_m_level", type=int, default=8)
    parser.add_argument("--train_bpg_m", type=int, default=5)
    parser.add_argument("--cls_ckpt", type=str, default="/content/tscope_cls/ckpts/tscope_cls_bpg_ft.pt")
    parser.add_argument("--phase", type=str, default="all", choices=["setup", "anchors_and_zs", "train", "eval_ft_and_kodak", "all"])
    args = parser.parse_args()

    t_all = time.perf_counter()
    py = sys.executable
    zs_ckpt = str(ROOT / "tscope_soup_full_tscope.pt")
    ft_ckpt = str(CKPT_DIR / "tscope_det_bpg_ft.pt")
    cls_ckpt = args.cls_ckpt

    all_bpg_dets = "fcos,frcnn_v1,frcnn_v2,retinanet_v1"
    all_jpeg_dets = "fcos,frcnn_v1,frcnn_v2"
    bpg_anchor_json = str(RES_DIR / "coco_bpg_anchor.json")
    jpeg_anchor_json = str(RES_DIR / "coco_jpeg_anchor.json")

    if args.phase in ("setup", "all"):
        run_step("1. Environment, Real libbpg Check, COCO+Kodak Download & Calibration", [
            py, str(ROOT / "setup_env_and_data.py")
        ])

    if args.phase in ("anchors_and_zs", "all"):
        run_step("2. Clean Uncompressed COCO 2017 val (5k) Backbone Calibration", [
            py, str(ROOT / "eval_coco_detection.py"),
            "--codec", "clean",
            "--variant", "anchor",
            "--detectors", "fcos,frcnn_v1,frcnn_v2,retinanet_v1,retinanet_v2",
            "--output_json", str(RES_DIR / "coco_clean_calibration.json"),
        ])
        run_step(f"3. Real BPG Anchor (m={args.bpg_m_level}, QP 44..28) on COCO 2017 val (5k)", [
            py, str(ROOT / "eval_coco_detection.py"),
            "--codec", "bpg",
            "--variant", "anchor",
            "--bpg_m_level", str(args.bpg_m_level),
            "--detectors", all_bpg_dets,
            "--output_json", bpg_anchor_json,
        ])
        run_step("4. Real JPEG Anchor (Q 10..65) on COCO 2017 val (5k)", [
            py, str(ROOT / "eval_coco_detection.py"),
            "--codec", "jpeg",
            "--variant", "anchor",
            "--detectors", all_jpeg_dets,
            "--output_json", jpeg_anchor_json,
        ])
        run_step(f"5a. Track A — T-SCOPE v3 Zero-Shot on Real BPG (m={args.bpg_m_level}, COCO 5k)", [
            py, str(ROOT / "eval_coco_detection.py"),
            "--codec", "bpg",
            "--variant", "tscope_zeroshot",
            "--ckpt", zs_ckpt,
            "--bpg_m_level", str(args.bpg_m_level),
            "--detectors", all_bpg_dets,
            "--anchor_json", bpg_anchor_json,
            "--output_json", str(RES_DIR / "coco_bpg_tscope_zeroshot.json"),
        ])
        run_step("5b. Track A — T-SCOPE v3 Zero-Shot on Real JPEG (COCO 5k)", [
            py, str(ROOT / "eval_coco_detection.py"),
            "--codec", "jpeg",
            "--variant", "tscope_zeroshot",
            "--ckpt", zs_ckpt,
            "--detectors", all_jpeg_dets,
            "--anchor_json", jpeg_anchor_json,
            "--output_json", str(RES_DIR / "coco_jpeg_tscope_zeroshot.json"),
        ])
        if Path(cls_ckpt).is_file():
            run_step(f"5c. Inter-Task Transfer — T-SCOPE-Cls -> Det (FCOS) on Real BPG (m={args.bpg_m_level}, COCO 5k)", [
                py, str(ROOT / "eval_coco_detection.py"),
                "--codec", "bpg",
                "--variant", "tscope_cls_transfer",
                "--ckpt", cls_ckpt,
                "--bpg_m_level", str(args.bpg_m_level),
                "--detectors", "fcos",
                "--anchor_json", bpg_anchor_json,
                "--output_json", str(RES_DIR / "coco_bpg_tscope_cls_transfer.json"),
            ])

    if args.phase in ("train", "all"):
        run_step("6. Track B — Fine-tune T-SCOPE-Det (FT) on COCO train + Real BPG STE", [
            py, str(ROOT / "train_tscope_det_bpg.py"),
            "--init_ckpt", zs_ckpt,
            "--out_ckpt", ft_ckpt,
            "--promote_ckpt", "",
            "--log_json", str(RES_DIR / "train_tscope_det_log.json"),
            "--batch_size", "12",
            "--proxy_batch_size", "24",
            "--crop_size", "320",
            "--max_steps", "3200",
            "--warmup_proxy_steps", "800",
            "--max_train_minutes", "46.0",
            "--val_every", "800",
            "--dev_images", "200",
            "--lr", "1.5e-4",
            "--w_fpn", "8.0",
            "--w_head", "4.0",
            "--w_rate", "1.35",
            "--beta_mse", "1.5",
            "--max_qp28_map_drop", "0.035",
            "--train_bpg_m", str(args.train_bpg_m),
            "--eval_bpg_m", str(args.bpg_m_level),
        ])

    if args.phase in ("eval_ft_and_kodak", "all"):
        run_step(f"7a. Track B — T-SCOPE-Det (FT) on Real BPG (m={args.bpg_m_level}, COCO 5k)", [
            py, str(ROOT / "eval_coco_detection.py"),
            "--codec", "bpg",
            "--variant", "tscope_det_ft",
            "--ckpt", ft_ckpt,
            "--bpg_m_level", str(args.bpg_m_level),
            "--detectors", all_bpg_dets,
            "--anchor_json", bpg_anchor_json,
            "--output_json", str(RES_DIR / "coco_bpg_tscope_det_ft.json"),
        ])
        run_step("7b. Track B — T-SCOPE-Det (FT) Zero-Shot Cross-Codec on Real JPEG (COCO 5k)", [
            py, str(ROOT / "eval_coco_detection.py"),
            "--codec", "jpeg",
            "--variant", "tscope_det_ft",
            "--ckpt", ft_ckpt,
            "--detectors", all_jpeg_dets,
            "--anchor_json", jpeg_anchor_json,
            "--output_json", str(RES_DIR / "coco_jpeg_tscope_det_ft.json"),
        ])
        run_step("8. Kodak (24 imgs) HVS Perceptual & A100 Complexity/Latency Profile", [
            py, str(ROOT / "eval_kodak_and_complexity.py"),
            "--zs_ckpt", zs_ckpt,
            "--ft_ckpt", ft_ckpt,
            "--bpg_m_level", str(args.bpg_m_level),
            "--output_json", str(RES_DIR / "kodak_hvs_and_complexity.json"),
        ])
        bundle_p = Path("/content/det_results_bundle.tar.gz")
        with tarfile.open(bundle_p, "w:gz") as tf:
            for f in sorted(RES_DIR.glob("*.json")):
                tf.add(f, arcname=f.name)
        print(f"[BUNDLE] Packed all JSONs -> {bundle_p}", flush=True)

    print(f"\n[PHASE '{args.phase}' COMPLETE] Elapsed: {(time.perf_counter() - t_all)/60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
