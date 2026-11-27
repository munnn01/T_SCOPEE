#!/usr/bin/env python3
"""
Aggregate all Inter-Task Transfer JSON results (`Det->Cls`, `Seg: DeepLabv3 & PSPNet`,
`Pose: DeepPose-ResNet50 & DeepPose-ResNet50-RLE`) into one unified `inter_task_summary.json`
with exact PCHIP & Poly3 BDBR, BD-Metric, and Lu et al. (IEEE TCSVT 2024, Table IV & Fig. 7d-i)
references.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from inter_task_utils import compute_bd_metrics


def _extract_points(per_qp: Dict[str, Any], qps: List[int], backbone: str, metric_key: str) -> List[Dict[str, Any]]:
    pts = []
    for qp in qps:
        qk = str(qp)
        if qk not in per_qp:
            continue
        row = per_qp[qk]
        if backbone not in row.get("backbones", {}):
            continue
        pts.append({
            "qp": int(qp),
            "bpp": row["bpp"],
            metric_key: row["backbones"][backbone][metric_key],
            "psnr_vs_orig_db": row.get("psnr_vs_orig_db"),
        })
    return pts


def _summarize_task(
    anchor_doc: Dict[str, Any],
    variant_docs: Dict[str, Dict[str, Any]],
    qps: List[int],
    backbones: Dict[str, str],
    metric_key: str,
    lu_refs: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    out_bb: Dict[str, Any] = {}
    anc_pq = anchor_doc["per_qp"]
    for bname, blabel in backbones.items():
        anc_pts = _extract_points(anc_pq, qps, bname, metric_key)
        anc_r = [p["bpp"] for p in anc_pts]
        anc_m = [p[metric_key] for p in anc_pts]
        variants_out: Dict[str, Any] = {
            "anchor": {
                "points": anc_pts,
                "bdbr_pchip_pct": 0.0,
                "bdbr_poly3_pct": 0.0,
                "bd_metric_pchip": 0.0,
            }
        }
        for vname, vdoc in variant_docs.items():
            v_pts = _extract_points(vdoc["per_qp"], qps, bname, metric_key)
            v_r = [p["bpp"] for p in v_pts]
            v_m = [p[metric_key] for p in v_pts]
            bd = compute_bd_metrics(anc_r, anc_m, v_r, v_m)
            variants_out[vname] = {
                "checkpoint": vdoc.get("checkpoint"),
                "points": v_pts,
                **bd,
            }
        out_bb[bname] = {
            "label": blabel,
            "clean_uncompressed": anchor_doc.get("clean_uncompressed", {}).get(bname),
            "lu2024_reference": lu_refs.get(bname, {}),
            "variants": variants_out,
        }
    return out_bb


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate Inter-Task Transfer JSON results")
    parser.add_argument("--results_dir", default="/content/tscope_inter_task/results")
    parser.add_argument("--cls_results_dir", default="/content/tscope_cls/results")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    cls_res_dir = Path(args.cls_results_dir)
    qps = [44, 41, 37, 34, 31, 28]

    # 1. Det -> Cls (combine with classification's identical anchor, zeroshot, cls_ft)
    cls_anchor = json.loads((cls_res_dir / "imagenet_bpg_anchor.json").read_text(encoding="utf-8"))
    cls_zs = json.loads((cls_res_dir / "imagenet_bpg_tscope_zeroshot.json").read_text(encoding="utf-8"))
    cls_ft = json.loads((cls_res_dir / "imagenet_bpg_tscope_cls_ft.json").read_text(encoding="utf-8"))
    det_to_cls = json.loads((res_dir / "det_to_cls_imagenet_bpg.json").read_text(encoding="utf-8"))

    det_to_cls_summary = _summarize_task(
        anchor_doc=cls_anchor,
        variant_docs={
            "tscope_zeroshot": cls_zs,
            "tscope_det_to_cls": det_to_cls,
            "tscope_cls_ft": cls_ft,
        },
        qps=qps,
        backbones={
            "resnet50": "ResNet50 (TorchVision IMAGENET1K_V1)",
            "swin_t": "Swin-T (TorchVision IMAGENET1K_V1)",
            "vit_b_16": "ViT-B/16 (TorchVision IMAGENET1K_V1)",
        },
        metric_key="top1_acc",
        lu_refs={
            "resnet50": {
                "det_to_cls_table_iv_bdbr_pct": -21.7,
                "det_to_cls_fig7d_poly3_bdbr_pct": -27.01,
                "det_to_cls_fig7d_pchip_bdbr_pct": -26.41,
                "in_task_cls_table_iii_bdbr_pct": -22.5,
            }
        },
    )

    # 2. Semantic Segmentation (VOC 2012 val, 1,449 imgs)
    seg_anchor = json.loads((res_dir / "voc_seg_bpg_anchor.json").read_text(encoding="utf-8"))
    seg_zs = json.loads((res_dir / "voc_seg_bpg_tscope_zeroshot.json").read_text(encoding="utf-8"))
    seg_det = json.loads((res_dir / "voc_seg_bpg_tscope_det_to_seg.json").read_text(encoding="utf-8"))
    seg_cls = json.loads((res_dir / "voc_seg_bpg_tscope_cls_to_seg.json").read_text(encoding="utf-8"))

    seg_summary = _summarize_task(
        anchor_doc=seg_anchor,
        variant_docs={
            "tscope_zeroshot": seg_zs,
            "tscope_det_to_seg": seg_det,
            "tscope_cls_to_seg": seg_cls,
        },
        qps=qps,
        backbones={
            "deeplabv3_r50": "DeepLabv3-ResNet50 (TorchVision DEFAULT, 21 VOC classes)",
            "pspnet_r50_d8": "PSPNet-ResNet50-d8 (OpenMMLab MMSeg voc12aug, 21 VOC classes)",
        },
        metric_key="mIoU",
        lu_refs={
            "deeplabv3_r50": {
                "det_to_seg_table_iv_bdbr_pct": -12.3,
                "cls_to_seg_table_iv_bdbr_pct": -12.6,
                "cls_to_seg_fig7h_poly3_bdbr_pct": -10.45,
                "cls_to_seg_fig7h_pchip_bdbr_pct": -9.94,
                "dataset_note": "Lu et al. did not specify segmentation dataset in PDF; evaluated on Pascal VOC 2012 val (1,449 imgs).",
            },
            "pspnet_r50_d8": {
                "det_to_seg_table_iv_bdbr_pct": -12.3,
                "det_to_seg_fig7e_poly3_bdbr_pct": -12.31,
                "det_to_seg_fig7e_pchip_bdbr_pct": -12.50,
                "cls_to_seg_table_iv_bdbr_pct": -12.6,
                "dataset_note": "Fig. 7(e) legend explicitly specifies PSPNet for Det->Seg (while Table IV column is labeled DeepLabV3).",
            },
        },
    )

    # 3. Pose Estimation (COCO 2017 val Keypoints)
    pose_anchor = json.loads((res_dir / "coco_pose_bpg_anchor.json").read_text(encoding="utf-8"))
    pose_zs = json.loads((res_dir / "coco_pose_bpg_tscope_zeroshot.json").read_text(encoding="utf-8"))
    pose_det = json.loads((res_dir / "coco_pose_bpg_tscope_det_to_pose.json").read_text(encoding="utf-8"))
    pose_cls = json.loads((res_dir / "coco_pose_bpg_tscope_cls_to_pose.json").read_text(encoding="utf-8"))

    pose_summary = _summarize_task(
        anchor_doc=pose_anchor,
        variant_docs={
            "tscope_zeroshot": pose_zs,
            "tscope_det_to_pose": pose_det,
            "tscope_cls_to_pose": pose_cls,
        },
        qps=qps,
        backbones={
            "deeppose_res50": "DeepPose-ResNet50 (OpenMMLab MMPose COCO-256x192 SmoothL1)",
            "deeppose_res50_rle": "DeepPose-ResNet50-RLE (OpenMMLab MMPose COCO-256x192 RLE)",
        },
        metric_key="AP",
        lu_refs={
            "deeppose_res50": {
                "det_to_pose_table_iv_bdbr_pct": -25.6,
                "det_to_pose_text_bdbr_pct": -24.6,
                "det_to_pose_fig7f_poly3_bdbr_pct": -24.66,
                "det_to_pose_fig7f_pchip_bdbr_pct": -25.04,
                "cls_to_pose_table_iv_bdbr_pct": -14.4,
                "cls_to_pose_fig7i_poly3_bdbr_pct": -12.47,
                "cls_to_pose_fig7i_pchip_bdbr_pct": -12.42,
                "dataset_note": "Lu et al. did not specify pose dataset in PDF; evaluated on COCO 2017 val Keypoints.",
            },
            "deeppose_res50_rle": {
                "det_to_pose_table_iv_bdbr_pct": -25.6,
                "cls_to_pose_table_iv_bdbr_pct": -14.4,
                "note": "Stronger RLE-trained DeepPose-ResNet50 reference evaluated on identical decoded crops.",
            },
        },
    )

    unified = {
        "schema_version": 1,
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "codec": "bpg",
        "codec_config": {
            "tool": "bpgenc/bpgdec (Bellard libbpg, x265)",
            "m_level": 8,
            "chroma": "420",
            "bit_depth": 8,
            "qps": qps,
        },
        "precision": "FP32 (A100 TF32 enabled)",
        "det_to_cls_imagenet": {
            "dataset": det_to_cls.get("dataset"),
            "backbones": det_to_cls_summary,
        },
        "semantic_segmentation_voc2012": {
            "dataset": seg_anchor.get("dataset"),
            "backbones": seg_summary,
        },
        "pose_estimation_coco2017": {
            "dataset": pose_anchor.get("dataset"),
            "backbones": pose_summary,
        },
    }

    out_path = res_dir / "inter_task_summary.json"
    out_path.write_text(json.dumps(unified, indent=2), encoding="utf-8")
    print(f"[DONE] Saved unified summary -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
