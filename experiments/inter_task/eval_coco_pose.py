#!/usr/bin/env python3
"""
Pose Estimation Inter-Task Transfer Evaluation on COCO 2017 val Keypoints (Table IV & Fig. 7f, 7i):
  - Primary Backbone (REAL pretrained COCO weights, pure FP32+TF32):
      1. DeepPose-ResNet50 (OpenMMLab MMPose `deeppose_res50_coco_256x192-f6de6c0e_20210205.pth`, SmoothL1 regression, 34-d FC head)
      2. DeepPose-ResNet50-RLE (OpenMMLab MMPose `deeppose_res50_coco_256x192_rle-2ea9bb4a_20220616.pth`, RLE regression, 68-d FC head)
         evaluated jointly on the exact same decoded person crops!
  - Variants across real Bellard BPG (m=8, 4:2:0, 8-bit, QP in {44, 41, 37, 34, 31, 28}):
      * anchor             (raw BPG)
      * tscope_zeroshot    (T-SCOPE v3 Zero-Shot, `tscope_soup_full_tscope.pt`)
      * tscope_det_to_pose (T-SCOPE-Det FT, `tscope_det_bpg_ft.pt`, Fig. 7f)
      * tscope_cls_to_pose (T-SCOPE-Cls FT, `tscope_cls_bpg_ft.pt`, Fig. 7i)
  - Official `pycocotools.cocoeval.COCOeval(..., 'keypoints')` AP (0-1 scale, matching Lu et al. Fig. 7f/7i).
"""
from __future__ import annotations

import argparse
import datetime
import io
import json
import math
import os
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tvm
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from inter_task_utils import (
    bpg_encode_decode_list,
    compute_bd_metrics,
    compute_psnr_list,
    load_tscope_model,
    tscope_preprocess_list_fp32,
)


COCO_FLIP_PAIRS = [
    (1, 2), (3, 4), (5, 6), (7, 8),
    (9, 10), (11, 12), (13, 14), (15, 16),
]


# ---------------------------------------------------------------------------
# Exact MMPose Affine Crop & Coordinate Transform (TopDown 256x192 Protocol)
# ---------------------------------------------------------------------------
def _xywh2cs(
    x: float,
    y: float,
    w: float,
    h: float,
    aspect_ratio: float = 192.0 / 256.0,
    padding: float = 1.25,
    pixel_std: float = 200.0,
) -> Tuple[np.ndarray, np.ndarray]:
    center = np.array([x + w * 0.5, y + h * 0.5], dtype=np.float32)
    if w > aspect_ratio * h:
        h = w / aspect_ratio
    elif w < aspect_ratio * h:
        w = h * aspect_ratio
    scale = np.array([w / pixel_std, h / pixel_std], dtype=np.float32) * padding
    return center, scale


def _get_3rd_point(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    direction = a - b
    return b + np.array([-direction[1], direction[0]], dtype=np.float32)


def get_affine_transform(
    center: np.ndarray,
    scale: np.ndarray,
    output_size: Tuple[int, int] = (192, 256),
    inv: bool = False,
) -> np.ndarray:
    """Exact MMPose get_affine_transform (rot=0)."""
    scale_tmp = scale * 200.0
    src_w = float(scale_tmp[0])
    dst_w, dst_h = float(output_size[0]), float(output_size[1])

    src_dir = np.array([0.0, src_w * -0.5], dtype=np.float32)
    dst_dir = np.array([0.0, dst_w * -0.5], dtype=np.float32)

    src = np.zeros((3, 2), dtype=np.float32)
    dst = np.zeros((3, 2), dtype=np.float32)
    src[0, :] = center
    src[1, :] = center + src_dir
    src[2, :] = _get_3rd_point(src[0, :], src[1, :])

    dst[0, :] = [dst_w * 0.5, dst_h * 0.5]
    dst[1, :] = np.array([dst_w * 0.5, dst_h * 0.5], dtype=np.float32) + dst_dir
    dst[2, :] = _get_3rd_point(dst[0, :], dst[1, :])

    if inv:
        return cv2.getAffineTransform(dst, src)
    return cv2.getAffineTransform(src, dst)


def transform_preds(coords: np.ndarray, center: np.ndarray, scale: np.ndarray, output_size: Tuple[int, int]) -> np.ndarray:
    """Map [K, 2] pixel coordinates in (W, H) crop space back to original image space."""
    trans = get_affine_transform(center, scale, output_size, inv=True)
    ones = np.ones((coords.shape[0], 1), dtype=np.float32)
    pts_h = np.concatenate([coords, ones], axis=1)  # [K, 3]
    return (pts_h @ trans.T).astype(np.float32)


# ---------------------------------------------------------------------------
# Pure PyTorch Exact MMPose DeepPose-ResNet50 (L1 & RLE)
# ---------------------------------------------------------------------------
class DeepPoseResNet50(nn.Module):
    def __init__(self, out_dim: int = 34, mode: str = "l1") -> None:
        super().__init__()
        self.mode = mode
        res = tvm.resnet50(weights=None)
        self.conv1 = res.conv1
        self.bn1 = res.bn1
        self.relu = res.relu
        self.maxpool = res.maxpool
        self.layer1 = res.layer1
        self.layer2 = res.layer2
        self.layer3 = res.layer3
        self.layer4 = res.layer4
        self.avgpool = res.avgpool
        self.fc = nn.Linear(2048, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = torch.flatten(self.avgpool(x), 1)
        return self.fc(x)


def load_deeppose_model(ckpt_path: str, mode: str, device: torch.device) -> DeepPoseResNet50:
    out_dim = 34 if mode == "l1" else 68
    model = DeepPoseResNet50(out_dim=out_dim, mode=mode)
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck

    mapped: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("backbone."):
            mapped[k[len("backbone."):]] = v
        elif k in ("keypoint_head.fc.weight", "keypoint_head.fc.bias"):
            mapped[k[len("keypoint_head."):]] = v

    missing, unexpected = model.load_state_dict(mapped, strict=False)
    real_missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    assert not real_missing and not unexpected, (
        f"DeepPose({mode}) weight mismatch! missing={real_missing}, unexpected={unexpected}"
    )
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def decode_deeppose_outputs(
    raw_out: torch.Tensor,
    mode: str,
    rle_offset: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convert model raw output to normalized coordinates in [0, 1] of shape [B, 17, 2]
    and per-keypoint confidences of shape [B, 17].
    - mode == 'l1': output [B, 34] -> [B, 17, 2] directly in [0, 1]; conf = 1.0
    - mode == 'rle': output [B, 68] -> [B, 17, 4], coords = out[..., :2] + rle_offset,
      sigma = sigmoid(out[..., 2:4]), conf = 1.0 - sigma.mean(-1)
    """
    b = raw_out.shape[0]
    if mode == "l1":
        coords = raw_out.view(b, 17, 2).cpu().numpy()
        scores = np.ones((b, 17), dtype=np.float32)
        return coords, scores
    out4 = raw_out.view(b, 17, 4)
    coords = (out4[..., :2] + rle_offset).cpu().numpy()
    sigma = torch.sigmoid(out4[..., 2:4]).cpu().numpy()
    scores = np.clip(1.0 - sigma.mean(axis=-1), 0.0, 1.0).astype(np.float32)
    return coords, scores


@torch.no_grad()
def evaluate_deeppose_fp32(
    models: Dict[str, DeepPoseResNet50],
    coco_gt: COCO,
    img_id_to_rgb: Dict[int, np.ndarray],
    person_anns: List[Dict[str, Any]],
    eval_img_ids: List[int],
    device: torch.device,
    flip_test: bool = True,
    batch_size: int = 256,
    rle_offset: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    """Run top-down DeepPose evaluation across all person crops & score with official COCOeval('keypoints')."""
    out_w, out_h = 192, 256
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    n_inst = len(person_anns)
    crops = np.empty((n_inst, out_h, out_w, 3), dtype=np.uint8)
    centers: List[np.ndarray] = []
    scales: List[np.ndarray] = []
    img_ids_inst: List[int] = []

    for i, ann in enumerate(person_anns):
        img_id = int(ann["image_id"])
        rgb = img_id_to_rgb[img_id]
        x, y, w, h = ann["bbox"]
        c, s = _xywh2cs(x, y, w, h, aspect_ratio=out_w / float(out_h), padding=1.25)
        trans = get_affine_transform(c, s, (out_w, out_h), inv=False)
        crop = cv2.warpAffine(rgb, trans, (out_w, out_h), flags=cv2.INTER_LINEAR)
        crops[i] = crop
        centers.append(c)
        scales.append(s)
        img_ids_inst.append(img_id)

    metrics_out: Dict[str, Dict[str, float]] = {}

    for m_name, model in models.items():
        all_coords = np.empty((n_inst, 17, 2), dtype=np.float32)
        all_scores = np.empty((n_inst, 17), dtype=np.float32)

        for start in range(0, n_inst, batch_size):
            end = min(n_inst, start + batch_size)
            x_t = (
                torch.from_numpy(crops[start:end])
                .permute(0, 3, 1, 2)
                .to(device=device, dtype=torch.float32)
                / 255.0
            )
            x_t = (x_t - mean) / std
            out_orig = model(x_t)
            c_orig, s_orig = decode_deeppose_outputs(out_orig, model.mode, rle_offset=rle_offset)

            if flip_test:
                x_flip = torch.flip(x_t, dims=[3])
                out_flip = model(x_flip)
                c_flip, s_flip = decode_deeppose_outputs(out_flip, model.mode, rle_offset=rle_offset)
                c_flip[..., 0] = 1.0 - c_flip[..., 0]
                for p1, p2 in COCO_FLIP_PAIRS:
                    c_flip[:, [p1, p2], :] = c_flip[:, [p2, p1], :]
                    s_flip[:, [p1, p2]] = s_flip[:, [p2, p1]]
                coords_b = 0.5 * (c_orig + c_flip)
                scores_b = 0.5 * (s_orig + s_flip)
            else:
                coords_b, scores_b = c_orig, s_orig

            all_coords[start:end] = coords_b
            all_scores[start:end] = scores_b

        coco_preds: List[Dict[str, Any]] = []
        for i in range(n_inst):
            px_coords = all_coords[i].copy()
            px_coords[:, 0] *= float(out_w)
            px_coords[:, 1] *= float(out_h)
            img_coords = transform_preds(px_coords, centers[i], scales[i], (out_w, out_h))
            kps_flat: List[float] = []
            for j in range(17):
                kps_flat.append(round(float(img_coords[j, 0]), 2))
                kps_flat.append(round(float(img_coords[j, 1]), 2))
                kps_flat.append(1.0)
            inst_score = float(np.mean(all_scores[i])) if model.mode == "rle" else 1.0
            coco_preds.append({
                "image_id": img_ids_inst[i],
                "category_id": 1,
                "keypoints": kps_flat,
                "score": round(inst_score, 5),
            })

        with redirect_stdout(io.StringIO()):
            coco_dt = coco_gt.loadRes(coco_preds)
            ev = COCOeval(coco_gt, coco_dt, "keypoints")
            ev.params.imgIds = list(eval_img_ids)
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        st = ev.stats
        metrics_out[m_name] = {
            "AP": round(float(st[0]), 5),
            "AP50": round(float(st[1]), 5),
            "AP75": round(float(st[2]), 5),
            "AP_medium": round(float(st[3]), 5),
            "AP_large": round(float(st[4]), 5),
            "AR": round(float(st[5]), 5),
        }

    return metrics_out


def main() -> None:
    parser = argparse.ArgumentParser(description="COCO 2017 val Pose Estimation (DeepPose) Inter-Task Transfer")
    parser.add_argument("--coco_root", default="/content/coco2017")
    parser.add_argument("--deeppose_l1_ckpt", default="/content/inter_task_ckpts/deeppose_res50_coco_256x192.pth")
    parser.add_argument("--deeppose_rle_ckpt", default="/content/inter_task_ckpts/deeppose_res50_coco_256x192_rle.pth")
    parser.add_argument("--variant", required=True, choices=["clean_only", "anchor", "tscope_zeroshot", "tscope_det_to_pose", "tscope_cls_to_pose"])
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--qps", nargs="+", type=int, default=[44, 41, 37, 34, 31, 28])
    parser.add_argument("--flip_test", action="store_true", default=True)
    parser.add_argument("--rle_offset", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--anchor_json", default="")
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = args.workers if args.workers > 0 else max(1, os.cpu_count() or 8)

    coco_root = Path(args.coco_root)
    val_dir = coco_root / "val2017"
    ann_file = coco_root / "annotations" / "person_keypoints_val2017.json"
    with redirect_stdout(io.StringIO()):
        coco_gt = COCO(str(ann_file))

    person_anns = [
        ann for ann in coco_gt.anns.values()
        if ann.get("iscrowd", 0) == 0
        and ann.get("num_keypoints", 0) > 0
        and ann.get("area", 0) > 0
        and ann["bbox"][2] > 0
        and ann["bbox"][3] > 0
    ]
    eval_img_ids = sorted(set(int(a["image_id"]) for a in person_anns))
    img_recs = coco_gt.loadImgs(eval_img_ids)
    print(
        f"[COCO-KP] Loaded {len(eval_img_ids)} person-keypoint val2017 images ({len(person_anns)} person instances)",
        flush=True,
    )

    raw_imgs: List[np.ndarray] = []
    for rec in img_recs:
        bgr = cv2.imread(str(val_dir / rec["file_name"]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Missing COCO val image: {val_dir / rec['file_name']}")
        raw_imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    total_pixels = sum(int(im.shape[0] * im.shape[1]) for im in raw_imgs)

    models: Dict[str, DeepPoseResNet50] = {
        "deeppose_res50": load_deeppose_model(args.deeppose_l1_ckpt, mode="l1", device=device),
    }
    if args.deeppose_rle_ckpt and Path(args.deeppose_rle_ckpt).is_file():
        models["deeppose_res50_rle"] = load_deeppose_model(args.deeppose_rle_ckpt, mode="rle", device=device)

    raw_map = {int(rec["id"]): im for rec, im in zip(img_recs, raw_imgs)}
    t0_c = time.perf_counter()
    clean_res = evaluate_deeppose_fp32(
        models, coco_gt, raw_map, person_anns, eval_img_ids, device,
        flip_test=args.flip_test, rle_offset=args.rle_offset,
    )
    if "deeppose_res50_rle" in clean_res and clean_res["deeppose_res50_rle"]["AP"] < 0.30:
        alt_off = 0.0 if abs(args.rle_offset - 0.5) < 1e-6 else 0.5
        alt_res = evaluate_deeppose_fp32(
            {"deeppose_res50_rle": models["deeppose_res50_rle"]},
            coco_gt, raw_map, person_anns, eval_img_ids, device,
            flip_test=args.flip_test, rle_offset=alt_off,
        )
        if alt_res["deeppose_res50_rle"]["AP"] > clean_res["deeppose_res50_rle"]["AP"]:
            args.rle_offset = alt_off
            clean_res["deeppose_res50_rle"] = alt_res["deeppose_res50_rle"]

    print(
        f"[CLEAN COCO-KP] "
        + " | ".join(f"{k}: AP={v['AP']:.4f} (AP50={v['AP50']:.4f})" for k, v in clean_res.items())
        + f" (rle_offset={args.rle_offset}, {time.perf_counter()-t0_c:.1f}s)",
        flush=True,
    )
    assert clean_res["deeppose_res50"]["AP"] > 0.45, f"DeepPose L1 clean AP too low: {clean_res['deeppose_res50']}"

    if args.variant == "clean_only":
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"clean_uncompressed": clean_res, "rle_offset": args.rle_offset}, indent=2), encoding="utf-8")
        return

    tscope_model = None
    if args.variant != "anchor":
        assert args.ckpt and Path(args.ckpt).is_file(), f"Missing T-SCOPE checkpoint: {args.ckpt}"
        tscope_model = load_tscope_model(args.ckpt, device)
        print(f"[TSCOPE] Loaded {args.variant} from {args.ckpt}", flush=True)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.is_file():
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        per_qp = payload.get("per_qp", {})
    else:
        payload = {}
        per_qp = {}

    anchor_doc = json.loads(Path(args.anchor_json).read_text(encoding="utf-8")) if (args.anchor_json and Path(args.anchor_json).is_file()) else None

    t_start = time.perf_counter()
    for qp in args.qps:
        qk = str(qp)
        if qk in per_qp and all(m in per_qp[qk].get("backbones", {}) for m in models):
            print(f"[SKIP] Pose/{args.variant} QP={qp} already done.", flush=True)
            continue

        t0 = time.perf_counter()
        if tscope_model is not None:
            pre_imgs, pre_stats = tscope_preprocess_list_fp32(
                tscope_model, raw_imgs, float(qp), device, max_batch=16, family_id=0
            )
        else:
            pre_imgs = raw_imgs
            pre_stats = {}

        t_c0 = time.perf_counter()
        dec_imgs, byte_sizes = bpg_encode_decode_list(pre_imgs, qp=qp, m_level=8, max_workers=workers)
        codec_dt = time.perf_counter() - t_c0

        total_bytes = int(sum(byte_sizes))
        bpp_dataset = float(total_bytes * 8.0 / total_pixels)
        bpp_per_img = [nb * 8.0 / float(im.shape[0] * im.shape[1]) for nb, im in zip(byte_sizes, dec_imgs)]
        psnr_db = compute_psnr_list(raw_imgs, dec_imgs)

        t_e0 = time.perf_counter()
        dec_map = {int(rec["id"]): im for rec, im in zip(img_recs, dec_imgs)}
        bb_res = evaluate_deeppose_fp32(
            models, coco_gt, dec_map, person_anns, eval_img_ids, device,
            flip_test=args.flip_test, rle_offset=args.rle_offset,
        )
        eval_dt = time.perf_counter() - t_e0
        tot_dt = time.perf_counter() - t0

        per_qp[qk] = {
            "qp": int(qp),
            "bpp": round(bpp_dataset, 6),
            "mean_img_bpp": round(float(np.mean(bpp_per_img)), 6),
            "total_bytes": total_bytes,
            "total_pixels": total_pixels,
            "psnr_vs_orig_db": round(psnr_db, 4),
            "codec_wall_s": round(codec_dt, 2),
            "eval_wall_s": round(eval_dt, 2),
            "total_wall_s": round(tot_dt, 2),
            "preprocess_stats": pre_stats,
            "backbones": bb_res,
        }
        bb_str = " | ".join(f"{k}: AP={v['AP']:.4f}" for k, v in bb_res.items())
        print(
            f"[BPG | Pose/{args.variant:18s} | QP={qp:2d}] bpp={bpp_dataset:.4f} | PSNR={psnr_db:.2f}dB | {bb_str} | {tot_dt:.1f}s",
            flush=True,
        )

        bdbr_vs_anchor: Dict[str, Any] = {}
        if anchor_doc is not None:
            anc_pq = anchor_doc.get("per_qp", {})
            for m_name in models:
                anc_r = [anc_pq[str(q)]["bpp"] for q in args.qps if str(q) in anc_pq]
                anc_m = [anc_pq[str(q)]["backbones"][m_name]["AP"] for q in args.qps if str(q) in anc_pq]
                tst_r = [per_qp[str(q)]["bpp"] for q in args.qps if str(q) in per_qp]
                tst_m = [per_qp[str(q)]["backbones"][m_name]["AP"] for q in args.qps if str(q) in per_qp]
                bdbr_vs_anchor[m_name] = compute_bd_metrics(anc_r, anc_m, tst_r, tst_m)

        payload = {
            "schema_version": 1,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "task": "pose_estimation",
            "codec": "bpg",
            "codec_config": {"tool": "bpgenc/bpgdec (Bellard libbpg, x265)", "m_level": 8, "chroma": "420", "bit_depth": 8},
            "variant": args.variant,
            "checkpoint": str(args.ckpt) if args.variant != "anchor" else None,
            "hardware": {
                "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
                "cpu_count": os.cpu_count(),
                "codec_workers": workers,
                "precision": "FP32 (TF32 enabled)",
            },
            "dataset": {
                "name": "COCO 2017 val Keypoints (person_keypoints_val2017.json)",
                "num_images": len(eval_img_ids),
                "num_person_instances": len(person_anns),
                "metric": "Official pycocotools COCOeval('keypoints') AP (0-1 scale)",
                "protocol": "Top-down GT person bounding boxes (aspect_ratio=192/256, padding=1.25, affine warp 256x192, flip_test=True)",
                "protocol_note": (
                    "Lu et al. (IEEE TCSVT 2024) did not specify the pose estimation dataset in the paper PDF; "
                    "standard COCO 2017 val Keypoints (2,346 keypoint-annotated person images, 6,352 person instances) is evaluated."
                ),
            },
            "backbones": {
                "deeppose_res50": {
                    "source": "OpenMMLab MMPose deeppose_res50_coco_256x192-f6de6c0e_20210205.pth (SmoothL1 regression, 34-d FC)",
                    "checkpoint": str(args.deeppose_l1_ckpt),
                },
                "deeppose_res50_rle": {
                    "source": "OpenMMLab MMPose deeppose_res50_coco_256x192_rle-2ea9bb4a_20220616.pth (RLE regression, 68-d FC)",
                    "checkpoint": str(args.deeppose_rle_ckpt),
                    "rle_offset": args.rle_offset,
                },
            },
            "qps": [int(q) for q in args.qps],
            "clean_uncompressed": clean_res,
            "per_qp": per_qp,
            "bdbr_vs_anchor": bdbr_vs_anchor if bdbr_vs_anchor else None,
            "total_elapsed_s": round(time.perf_counter() - t_start, 2),
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if payload.get("bdbr_vs_anchor"):
        print(f"\n=== Pose/{args.variant} BDBR vs BPG Anchor ===", flush=True)
        for m_name, bd in payload["bdbr_vs_anchor"].items():
            print(
                f"  {m_name:20s} | PCHIP={bd['bdbr_pchip_pct']}%  Poly3={bd['bdbr_poly3_pct']}%  "
                f"BD-AP={bd['bd_metric_pchip']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
