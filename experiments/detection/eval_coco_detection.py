#!/usr/bin/env python3
"""
Full COCO 2017 val (5,000 images) Object Detection Evaluator for:
  - Clean uncompressed calibration check
  - Real Bellard BPG (QP in {44, 41, 37, 34, 31, 28})
  - Real libjpeg-turbo JPEG (Q in {10, 20, 30, 40, 50, 65})
Across Anchor, T-SCOPE v3 Zero-Shot, and T-SCOPE-Det (FT)
on TorchVision frozen detectors:
  - FCOS (ResNet50-FPN)
  - Faster R-CNN (ResNet50-FPN v1 & v2)
  - RetinaNet (ResNet50-FPN v1 & v2)
Uses official pycocotools COCOeval AP@[0.50:0.95] (0-1 scale matching Lu et al. 2024) + AP50.
Resumable per-QP JSON saving so zero work is lost.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from codecs_and_metrics import (
    bpg_encode_decode_batch_parallel,
    bpg_qp_to_severity,
    compute_bd_metrics,
    jpeg_encode_decode_batch_parallel,
    jpeg_q_to_severity,
    load_tscope_model,
    tscope_preprocess_rgb_batch,
)


DETECTOR_REGISTRY = {
    "fcos": "FCOS (ResNet50-FPN)",
    "frcnn_v1": "Faster R-CNN (ResNet50-FPN v1)",
    "frcnn_v2": "Faster R-CNN (ResNet50-FPN v2)",
    "retinanet_v1": "RetinaNet (ResNet50-FPN v1)",
    "retinanet_v2": "RetinaNet (ResNet50-FPN v2)",
}


def load_detectors(names: Sequence[str], device: torch.device) -> Dict[str, torch.nn.Module]:
    from torchvision.models.detection import (
        FCOS_ResNet50_FPN_Weights,
        FasterRCNN_ResNet50_FPN_V2_Weights,
        FasterRCNN_ResNet50_FPN_Weights,
        RetinaNet_ResNet50_FPN_V2_Weights,
        RetinaNet_ResNet50_FPN_Weights,
        fasterrcnn_resnet50_fpn,
        fasterrcnn_resnet50_fpn_v2,
        fcos_resnet50_fpn,
        retinanet_resnet50_fpn,
        retinanet_resnet50_fpn_v2,
    )

    models: Dict[str, torch.nn.Module] = {}
    for name in names:
        if name == "fcos":
            m = fcos_resnet50_fpn(weights=FCOS_ResNet50_FPN_Weights.DEFAULT)
        elif name == "frcnn_v1":
            m = fasterrcnn_resnet50_fpn(weights=FasterRCNN_ResNet50_FPN_Weights.DEFAULT)
        elif name == "frcnn_v2":
            m = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT)
        elif name == "retinanet_v1":
            m = retinanet_resnet50_fpn(weights=RetinaNet_ResNet50_FPN_Weights.DEFAULT)
        elif name == "retinanet_v2":
            m = retinanet_resnet50_fpn_v2(weights=RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT)
        else:
            raise ValueError(f"Unknown detector: {name}")
        m.to(device).eval()
        for p in m.parameters():
            p.requires_grad_(False)
        models[name] = m
        print(f"[DET] Loaded {name} ({DETECTOR_REGISTRY[name]})", flush=True)
    return models


def run_coco_eval(coco_gt: COCO, preds: List[Dict[str, Any]], img_ids: List[int]) -> Dict[str, float]:
    if not preds:
        return {
            "mAP": 0.0,
            "AP50": 0.0,
            "AP75": 0.0,
            "AP_small": 0.0,
            "AP_medium": 0.0,
            "AP_large": 0.0,
        }
    with redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(preds)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.imgIds = list(img_ids)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    st = ev.stats
    return {
        "mAP": round(float(st[0]), 5),
        "AP50": round(float(st[1]), 5),
        "AP75": round(float(st[2]), 5),
        "AP_small": round(float(st[3]), 5),
        "AP_medium": round(float(st[4]), 5),
        "AP_large": round(float(st[5]), 5),
    }


@torch.no_grad()
def evaluate_single_operating_point(
    coco_gt: COCO,
    img_records: List[Dict[str, Any]],
    val_dir: Path,
    detectors: Dict[str, torch.nn.Module],
    device: torch.device,
    codec: str,
    q_val: int,
    tscope_model: Optional[torch.nn.Module],
    severity: float,
    bpg_m_level: int = 8,
    det_batch_size: int = 16,
    chunk_size: int = 128,
    score_thresh: float = 0.001,
    codec_workers: Optional[int] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    preds_by_det: Dict[str, List[Dict[str, Any]]] = {k: [] for k in detectors}
    total_bits = 0
    total_pixels = 0
    per_img_bpps: List[float] = []
    img_ids = [r["id"] for r in img_records]

    n_total = len(img_records)
    chunk_starts = list(range(0, n_total, chunk_size))

    def _codec_only_chunk(pre_rgbs: List[np.ndarray]) -> Tuple[List[np.ndarray], List[int]]:
        if codec == "clean":
            return pre_rgbs, [0] * len(pre_rgbs)
        if codec == "bpg":
            return bpg_encode_decode_batch_parallel(
                pre_rgbs, [q_val] * len(pre_rgbs), m_level=bpg_m_level, max_workers=codec_workers
            )
        if codec == "jpeg":
            return jpeg_encode_decode_batch_parallel(
                pre_rgbs, [q_val] * len(pre_rgbs), subsampling=2, max_workers=codec_workers
            )
        raise ValueError(f"Unsupported codec: {codec}")

    def _load_and_pre_chunk(c_start: int) -> Tuple[List[Dict[str, Any]], List[np.ndarray]]:
        chunk_recs = img_records[c_start : c_start + chunk_size]
        raw_rgbs: List[np.ndarray] = []
        for r in chunk_recs:
            im_bgr = cv2.imread(str(val_dir / r["file_name"]), cv2.IMREAD_COLOR)
            if im_bgr is None:
                raise FileNotFoundError(f"Missing COCO image: {val_dir / r['file_name']}")
            raw_rgbs.append(cv2.cvtColor(im_bgr, cv2.COLOR_BGR2RGB))
        if tscope_model is not None:
            pre_rgbs = tscope_preprocess_rgb_batch(
                tscope_model, raw_rgbs, severity=severity, device=device, family_id=0, use_bf16=False
            )
        else:
            pre_rgbs = raw_rgbs
        return chunk_recs, pre_rgbs

    from concurrent.futures import ThreadPoolExecutor as _TPE

    with _TPE(max_workers=1) as prefetch_ex:
        next_fut = None
        next_recs = None
        if chunk_starts:
            recs0, pre0 = _load_and_pre_chunk(chunk_starts[0])
            next_recs = recs0
            next_fut = prefetch_ex.submit(_codec_only_chunk, pre0)

        for ci, c_start in enumerate(chunk_starts):
            assert next_fut is not None and next_recs is not None
            chunk_recs = next_recs
            dec_rgbs, byte_sizes = next_fut.result()

            if ci + 1 < len(chunk_starts):
                recs_n, pre_n = _load_and_pre_chunk(chunk_starts[ci + 1])
                next_recs = recs_n
                next_fut = prefetch_ex.submit(_codec_only_chunk, pre_n)
            else:
                next_recs = None
                next_fut = None

            for img_arr, n_b in zip(dec_rgbs, byte_sizes):
                pix = int(img_arr.shape[0] * img_arr.shape[1])
                bits = int(n_b) * 8
                total_bits += bits
                total_pixels += pix
                per_img_bpps.append(bits / float(pix))

            # STRICTLY FP32 (A100 TF32 enabled): BF16 corrupts FCOS RegressionHead exp/stride mAP by -0.08!
            for b_start in range(0, len(dec_rgbs), det_batch_size):
                b_rgbs = dec_rgbs[b_start : b_start + det_batch_size]
                b_recs = chunk_recs[b_start : b_start + det_batch_size]
                tensors = [
                    torch.from_numpy(im).to(device=device, dtype=torch.float32).permute(2, 0, 1).contiguous() / 255.0
                    for im in b_rgbs
                ]
                for d_name, d_model in detectors.items():
                    outs = d_model(tensors)
                    det_preds = preds_by_det[d_name]
                    for rec, out in zip(b_recs, outs):
                        scores = out["scores"]
                        keep = scores >= score_thresh
                        if not bool(keep.any()):
                            continue
                        boxes = out["boxes"][keep].detach().cpu().numpy()
                        sc_np = scores[keep].detach().cpu().numpy()
                        lbl_np = out["labels"][keep].detach().cpu().numpy()
                        img_id = int(rec["id"])
                        x1 = boxes[:, 0]
                        y1 = boxes[:, 1]
                        w = boxes[:, 2] - x1
                        h = boxes[:, 3] - y1
                        for j in range(len(sc_np)):
                            det_preds.append({
                                "image_id": img_id,
                                "category_id": int(lbl_np[j]),
                                "bbox": [
                                    round(float(x1[j]), 2),
                                    round(float(y1[j]), 2),
                                    round(float(w[j]), 2),
                                    round(float(h[j]), 2),
                                ],
                                "score": round(float(sc_np[j]), 5),
                            })
            if device.type == "cuda":
                torch.cuda.empty_cache()

            done = min(c_start + chunk_size, n_total)
            if done % 1024 == 0 or done == n_total:
                el = time.perf_counter() - t0
                bpp_now = (total_bits / max(1, total_pixels)) if codec != "clean" else 0.0
                print(
                    f"  [{codec} Q={q_val}] {done}/{n_total} imgs ({el:.1f}s, bpp={bpp_now:.4f})",
                    flush=True,
                )

    dt = time.perf_counter() - t0
    bpp_dataset = (total_bits / max(1, total_pixels)) if codec != "clean" else 0.0
    bpp_mean_img = float(np.mean(per_img_bpps)) if (per_img_bpps and codec != "clean") else 0.0

    det_metrics = {}
    for d_name in detectors:
        m = run_coco_eval(coco_gt, preds_by_det[d_name], img_ids)
        det_metrics[d_name] = m
        print(
            f"  --> {d_name:<12} | bpp={bpp_dataset:.4f} (mean_img={bpp_mean_img:.4f}) | "
            f"mAP={m['mAP']:.4f} | AP50={m['AP50']:.4f}",
            flush=True,
        )

    return {
        "q_val": int(q_val),
        "severity": round(float(severity), 5) if tscope_model is not None else None,
        "num_images": n_total,
        "total_bits": int(total_bits),
        "total_pixels": int(total_pixels),
        "bpp": round(float(bpp_dataset), 5),
        "mean_img_bpp": round(float(bpp_mean_img), 5),
        "wall_sec": round(float(dt), 2),
        "detectors": det_metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="COCO 2017 val Object Detection RD Evaluation")
    parser.add_argument("--coco_root", type=str, default="/content/coco2017")
    parser.add_argument("--codec", type=str, required=True, choices=["clean", "bpg", "jpeg"])
    parser.add_argument(
        "--variant",
        type=str,
        required=True,
        choices=["anchor", "tscope_zeroshot", "tscope_det_ft", "tscope_cls_transfer"],
    )
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--detectors", type=str, default="fcos,frcnn_v1,frcnn_v2,retinanet_v1")
    parser.add_argument("--q_values", type=str, default="")
    parser.add_argument("--max_images", type=int, default=0, help="0 = full 5000 val2017 images")
    parser.add_argument("--bpg_m_level", type=int, default=8)
    parser.add_argument("--det_batch_size", type=int, default=8)
    parser.add_argument("--chunk_size", type=int, default=128)
    parser.add_argument("--calib_json", type=str, default="/content/results/env_calibration.json")
    parser.add_argument("--anchor_json", type=str, default="")
    parser.add_argument("--output_json", type=str, required=True)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    coco_root = Path(args.coco_root)
    val_dir = coco_root / "val2017"
    ann_file = coco_root / "annotations" / "instances_val2017.json"
    with redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(ann_file))

    all_ids = sorted(coco_gt.getImgIds())
    if args.max_images > 0 and args.max_images < len(all_ids):
        idx_arr = np.linspace(0, len(all_ids) - 1, args.max_images, dtype=int)
        img_ids = [all_ids[i] for i in idx_arr]
    else:
        img_ids = all_ids
    img_records = coco_gt.loadImgs(img_ids)

    det_names = [x.strip() for x in args.detectors.split(",") if x.strip()]
    detectors = load_detectors(det_names, device)

    tscope_model = None
    if args.variant != "anchor":
        if not args.ckpt or not Path(args.ckpt).is_file():
            raise FileNotFoundError(f"Checkpoint required for {args.variant}: {args.ckpt}")
        tscope_model, _ = load_tscope_model(Path(args.ckpt), device=device)
        print(f"[TSCOPE] Loaded {args.variant} from {args.ckpt}", flush=True)

    jpeg_sev_map: Optional[Dict[int, float]] = None
    if args.codec == "jpeg" and args.calib_json and Path(args.calib_json).is_file():
        calib = json.loads(Path(args.calib_json).read_text(encoding="utf-8"))
        raw_map = calib.get("jpeg_psnr_matched_severity_map", {})
        if raw_map:
            jpeg_sev_map = {int(k): float(v) for k, v in raw_map.items()}
            print(f"[CALIB] Using Kodak PSNR-matched JPEG severity map: {jpeg_sev_map}", flush=True)

    if args.q_values:
        q_list = [int(x.strip()) for x in args.q_values.split(",") if x.strip()]
    elif args.codec == "clean":
        q_list = [0]
    elif args.codec == "bpg":
        q_list = [44, 41, 37, 34, 31, 28]
    else:
        q_list = [10, 20, 30, 40, 50, 65]

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file():
        doc = json.loads(out_path.read_text(encoding="utf-8"))
        results_by_q: Dict[str, Any] = doc.get("per_q", {})
        summary_doc: Dict[str, Any] = doc
    else:
        results_by_q = {}
        summary_doc = {}

    for q_val in q_list:
        q_key = str(q_val)
        if q_key in results_by_q:
            existing_dets = set(results_by_q[q_key].get("detectors", {}).keys())
            if set(det_names).issubset(existing_dets) and results_by_q[q_key].get("num_images") == len(img_records):
                print(f"[SKIP] {args.codec} {args.variant} Q={q_val} already cached in {out_path}", flush=True)
                continue

        if args.codec == "bpg":
            sev = bpg_qp_to_severity(q_val)
        elif args.codec == "jpeg":
            sev = jpeg_q_to_severity(q_val, custom_map=jpeg_sev_map)
        else:
            sev = 0.0

        print(f"\n=== Evaluating {args.codec.upper()} | {args.variant} | Q={q_val} (sev={sev:.3f}) | N={len(img_records)} ===", flush=True)
        res = evaluate_single_operating_point(
            coco_gt=coco_gt,
            img_records=img_records,
            val_dir=val_dir,
            detectors=detectors,
            device=device,
            codec=args.codec,
            q_val=q_val,
            tscope_model=tscope_model,
            severity=sev,
            bpg_m_level=args.bpg_m_level,
            det_batch_size=args.det_batch_size,
            chunk_size=args.chunk_size,
            codec_workers=min(10, max(2, (os.cpu_count() or 8) - 2)),
        )
        results_by_q[q_key] = res

        summary_doc = {
            "dataset": "COCO 2017 val",
            "num_images": len(img_records),
            "codec": args.codec,
            "bpg_m_level": args.bpg_m_level if args.codec == "bpg" else None,
            "variant": args.variant,
            "ckpt": str(args.ckpt) if args.ckpt else None,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "q_values": q_list,
            "detectors": {d: DETECTOR_REGISTRY[d] for d in det_names},
            "per_q": results_by_q,
        }

        if args.anchor_json and Path(args.anchor_json).is_file() and args.codec != "clean":
            anc_doc = json.loads(Path(args.anchor_json).read_text(encoding="utf-8"))
            anc_per_q = anc_doc.get("per_q", {})
            bdbr_summary: Dict[str, Any] = {}
            for d_name in det_names:
                anc_r, anc_map, anc_ap50 = [], [], []
                for qk, row in anc_per_q.items():
                    if d_name in row.get("detectors", {}):
                        anc_r.append(row["bpp"])
                        anc_map.append(row["detectors"][d_name]["mAP"])
                        anc_ap50.append(row["detectors"][d_name]["AP50"])
                tst_r, tst_map, tst_ap50 = [], [], []
                for qk, row in results_by_q.items():
                    if d_name in row.get("detectors", {}):
                        tst_r.append(row["bpp"])
                        tst_map.append(row["detectors"][d_name]["mAP"])
                        tst_ap50.append(row["detectors"][d_name]["AP50"])
                bdbr_summary[d_name] = {
                    "mAP": compute_bd_metrics(anc_r, anc_map, tst_r, tst_map),
                    "AP50": compute_bd_metrics(anc_r, anc_ap50, tst_r, tst_ap50),
                }
            summary_doc["bdbr_vs_anchor"] = bdbr_summary

        out_path.write_text(json.dumps(summary_doc, indent=2), encoding="utf-8")

    print(f"\n[DONE] Saved evaluation JSON -> {out_path}", flush=True)
    if "bdbr_vs_anchor" in summary_doc:
        print("=== BDBR vs Anchor Summary ===", flush=True)
        for d_name, bd in summary_doc["bdbr_vs_anchor"].items():
            m = bd["mAP"]
            a50 = bd["AP50"]
            print(
                f"  {d_name:<14} | mAP BDBR: PCHIP={m['bdbr_pchip_pct']}%  Poly3={m['bdbr_poly3_pct']}%  "
                f"BD-mAP={m['bd_metric_pchip']} | AP50 PCHIP={a50['bdbr_pchip_pct']}%",
                flush=True,
            )


if __name__ == "__main__":
    main()
