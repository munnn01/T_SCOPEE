#!/usr/bin/env python3
"""
Semantic Segmentation Inter-Task Transfer Evaluation on Pascal VOC 2012 val (1,449 images, 21 classes):
  - Backbones (both REAL pretrained 21-class VOC weights, pure FP32+TF32):
      1. DeepLabv3-ResNet50 (TorchVision `DeepLabV3_ResNet50_Weights.DEFAULT`, clean mIoU ~77.8%)
      2. PSPNet-ResNet50-d8 (OpenMMLab MMSegmentation `pspnet_r50-d8_512x512_20k_voc12aug`, clean mIoU ~76.8%)
  - Variants across real Bellard BPG (m=8, 4:2:0, 8-bit, QP in {44, 41, 37, 34, 31, 28}):
      * anchor            (raw BPG)
      * tscope_zeroshot   (T-SCOPE v3 Zero-Shot, `tscope_soup_full_tscope.pt`)
      * tscope_det_to_seg (T-SCOPE-Det FT, `tscope_det_bpg_ft.pt`, Fig. 7e)
      * tscope_cls_to_seg (T-SCOPE-Cls FT, `tscope_cls_bpg_ft.pt`, Fig. 7h)
  - Shares the exact same BPG-encoded/decoded images per (variant, QP) across BOTH DeepLabv3 and PSPNet!
  - Note: Lu et al. (IEEE TCSVT 2024) did not specify the semantic segmentation dataset in the PDF;
    Pascal VOC 2012 val (1,449 images, 21 classes, mIoU 0-100) is used transparently and documented in JSON metadata.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models.segmentation as tvseg
from PIL import Image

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


VOC_CLASSES = [
    "background", "aeroplane", "bicycle", "bird", "boat", "bottle", "bus",
    "car", "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
    "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]


# ---------------------------------------------------------------------------
# Pure PyTorch Exact MMSegmentation PSPNet-ResNet50-d8 (ResNetV1c + PSPHead)
# ---------------------------------------------------------------------------
class ConvBNReLU(nn.Module):
    """Matches MMSeg ConvModule state_dict naming (`conv.*`, `bn.*`)."""

    def __init__(self, in_ch: int, out_ch: int, kernel_size: int, padding: int = 0) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))


class MMBottleneck(nn.Module):
    expansion = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        dilation: int = 1,
        downsample: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes,
            planes,
            kernel_size=3,
            stride=stride,
            padding=dilation,
            dilation=dilation,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class MMResNetV1c50D8(nn.Module):
    """Exact MMSegmentation ResNetV1c-50 (dilations=(1,1,2,4), strides=(1,2,1,1), contract_dilation=True)."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.inplanes = 64
        self.layer1 = self._make_layer(64, 3, stride=1, dilation=1, contract_dilation=True)
        self.layer2 = self._make_layer(128, 4, stride=2, dilation=1, contract_dilation=True)
        self.layer3 = self._make_layer(256, 6, stride=1, dilation=2, contract_dilation=True)
        self.layer4 = self._make_layer(512, 3, stride=1, dilation=4, contract_dilation=True)

    def _make_layer(
        self,
        planes: int,
        blocks: int,
        stride: int,
        dilation: int,
        contract_dilation: bool = True,
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * MMBottleneck.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * MMBottleneck.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * MMBottleneck.expansion),
            )
        first_dilation = max(1, dilation // 2) if (contract_dilation and dilation > 1) else dilation
        layers = [MMBottleneck(self.inplanes, planes, stride=stride, dilation=first_dilation, downsample=downsample)]
        self.inplanes = planes * MMBottleneck.expansion
        for _ in range(1, blocks):
            layers.append(MMBottleneck(self.inplanes, planes, stride=1, dilation=dilation))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return x


class MMPSPHead(nn.Module):
    """Exact MMSegmentation PSPHead (pool_scales=(1,2,3,6), channels=512, align_corners=False)."""

    def __init__(
        self,
        in_channels: int = 2048,
        channels: int = 512,
        pool_scales: Tuple[int, ...] = (1, 2, 3, 6),
        num_classes: int = 21,
        align_corners: bool = False,
    ) -> None:
        super().__init__()
        self.align_corners = align_corners
        self.psp_modules = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(scale),
                ConvBNReLU(in_channels, channels, kernel_size=1, padding=0),
            )
            for scale in pool_scales
        ])
        self.bottleneck = ConvBNReLU(
            in_channels + len(pool_scales) * channels,
            channels,
            kernel_size=3,
            padding=1,
        )
        self.conv_seg = nn.Conv2d(channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        feats = [x]
        for ppm in self.psp_modules:
            p = ppm(x)
            p = F.interpolate(p, size=(h, w), mode="bilinear", align_corners=self.align_corners)
            feats.append(p)
        out = self.bottleneck(torch.cat(feats, dim=1))
        return self.conv_seg(out)


class MMPSPNetVOC(nn.Module):
    def __init__(self, num_classes: int = 21) -> None:
        super().__init__()
        self.backbone = MMResNetV1c50D8()
        self.decode_head = MMPSPHead(num_classes=num_classes, align_corners=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        feat = self.backbone(x)
        logits = self.decode_head(feat)
        return F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)


def load_pspnet_voc(ckpt_path: str, device: torch.device) -> nn.Module:
    model = MMPSPNetVOC(num_classes=21)
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    filtered_sd = {k: v for k, v in sd.items() if not k.startswith("auxiliary_head.")}
    missing, unexpected = model.load_state_dict(filtered_sd, strict=True)
    assert not missing and not unexpected, f"PSPNet state_dict mismatch: missing={missing}, unexpected={unexpected}"
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_deeplabv3_voc(device: torch.device) -> nn.Module:
    model = tvseg.deeplabv3_resnet50(weights=tvseg.DeepLabV3_ResNet50_Weights.DEFAULT).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_voc_val_dataset(voc_root: Path) -> Tuple[List[str], List[np.ndarray], List[np.ndarray]]:
    val_txt = voc_root / "ImageSets" / "Segmentation" / "val.txt"
    val_ids = [ln.strip() for ln in val_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
    imgs: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    for vid in val_ids:
        with Image.open(voc_root / "JPEGImages" / f"{vid}.jpg") as im:
            imgs.append(np.asarray(im.convert("RGB"), dtype=np.uint8).copy())
        with Image.open(voc_root / "SegmentationClass" / f"{vid}.png") as mk:
            masks.append(np.asarray(mk, dtype=np.uint8).copy())
    return val_ids, imgs, masks


def compute_miou_from_conf(conf: np.ndarray) -> Dict[str, Any]:
    inter = np.diag(conf).astype(np.float64)
    gt_sum = conf.sum(axis=1).astype(np.float64)
    pred_sum = conf.sum(axis=0).astype(np.float64)
    union = gt_sum + pred_sum - inter
    iou_per_cls = np.where(union > 0, inter / np.maximum(union, 1.0), 0.0) * 100.0
    miou = float(np.mean(iou_per_cls))
    pixel_acc = float(inter.sum() / max(conf.sum(), 1) * 100.0)
    mean_acc = float(np.mean(np.where(gt_sum > 0, inter / np.maximum(gt_sum, 1.0), 0.0)) * 100.0)
    return {
        "mIoU": round(miou, 4),
        "pixel_acc": round(pixel_acc, 4),
        "mean_class_acc": round(mean_acc, 4),
        "per_class_iou": {VOC_CLASSES[i]: round(float(iou_per_cls[i]), 2) for i in range(21)},
    }


@torch.no_grad()
def evaluate_seg_models_fp32(
    models: Dict[str, Tuple[nn.Module, str, int]],
    rgb_list: Sequence[np.ndarray],
    gt_masks: Sequence[np.ndarray],
    device: torch.device,
) -> Dict[str, Dict[str, Any]]:
    """
    Evaluate segmentation models in pure FP32+TF32 on decoded RGB images.
    `models[name] = (module, model_kind, resize_short)`.
    Groups images by identical (H, W) for fast batched GPU inference!
    """
    mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    groups: Dict[Tuple[int, int], List[int]] = {}
    for idx, im in enumerate(rgb_list):
        groups.setdefault((im.shape[0], im.shape[1]), []).append(idx)

    confs = {name: np.zeros((21, 21), dtype=np.int64) for name in models}
    batch_limit = 8

    for (h, w), indices in groups.items():
        for start in range(0, len(indices), batch_limit):
            sub_idx = indices[start : start + batch_limit]
            batch_np = np.stack([rgb_list[i] for i in sub_idx], axis=0)
            x_base = (
                torch.from_numpy(batch_np)
                .to(device=device, dtype=torch.float32)
                .permute(0, 3, 1, 2)
                .contiguous()
                / 255.0
            )
            gts = [gt_masks[i].astype(np.int64) for i in sub_idx]

            for m_name, (mod, kind, resize_short) in models.items():
                if resize_short > 0:
                    scale = resize_short / float(min(h, w))
                    nh, nw = int(round(h * scale)), int(round(w * scale))
                    x_in = F.interpolate(x_base, size=(nh, nw), mode="bilinear", align_corners=False)
                else:
                    x_in = x_base
                x_in = (x_in - mean) / std
                if kind == "torchvision":
                    logits = mod(x_in)["out"]
                else:
                    logits = mod(x_in)
                if logits.shape[-2:] != (h, w):
                    logits = F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
                preds = logits.argmax(dim=1).cpu().numpy()
                conf = confs[m_name]
                for b_k, gt in enumerate(gts):
                    pred = preds[b_k]
                    valid = (gt >= 0) & (gt < 21)
                    idx_flat = gt[valid] * 21 + pred[valid]
                    conf += np.bincount(idx_flat, minlength=21 * 21).reshape(21, 21)

    return {m_name: compute_miou_from_conf(conf) for m_name, conf in confs.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pascal VOC 2012 val Semantic Segmentation Inter-Task Transfer")
    parser.add_argument("--voc_root", default="/content/voc2012/VOCdevkit/VOC2012")
    parser.add_argument("--pspnet_ckpt", default="/content/inter_task_ckpts/pspnet_r50-d8_512x512_20k_voc12aug.pth")
    parser.add_argument("--variant", required=True, choices=["clean_only", "anchor", "tscope_zeroshot", "tscope_det_to_seg", "tscope_cls_to_seg"])
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--qps", nargs="+", type=int, default=[44, 41, 37, 34, 31, 28])
    parser.add_argument("--deeplab_resize_short", type=int, default=520)
    parser.add_argument("--pspnet_resize_short", type=int, default=512)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--anchor_json", default="")
    parser.add_argument("--output_json", required=True)
    args = parser.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = args.workers if args.workers > 0 else max(1, os.cpu_count() or 8)

    voc_root = Path(args.voc_root)
    val_ids, raw_imgs, gt_masks = load_voc_val_dataset(voc_root)
    assert len(val_ids) == 1449, f"Expected 1449 VOC val images, got {len(val_ids)}"
    total_pixels = sum(int(im.shape[0] * im.shape[1]) for im in raw_imgs)
    print(f"[VOC] Loaded {len(val_ids)} val images (total_pixels={total_pixels:,})", flush=True)

    dlv3 = load_deeplabv3_voc(device)
    pspnet = load_pspnet_voc(args.pspnet_ckpt, device)
    seg_models = {
        "deeplabv3_r50": (dlv3, "torchvision", args.deeplab_resize_short),
        "pspnet_r50_d8": (pspnet, "mmseg", args.pspnet_resize_short),
    }

    t0_clean = time.perf_counter()
    clean_res = evaluate_seg_models_fp32(seg_models, raw_imgs, gt_masks, device)
    print(
        f"[CLEAN VOC 2012 val] DeepLabv3={clean_res['deeplabv3_r50']['mIoU']:.3f}% | "
        f"PSPNet={clean_res['pspnet_r50_d8']['mIoU']:.3f}% ({time.perf_counter()-t0_clean:.1f}s)",
        flush=True,
    )
    assert clean_res["deeplabv3_r50"]["mIoU"] > 70.0, f"Unexpectedly low DeepLabv3 clean mIoU: {clean_res['deeplabv3_r50']['mIoU']}"
    assert clean_res["pspnet_r50_d8"]["mIoU"] > 65.0, f"Unexpectedly low PSPNet clean mIoU: {clean_res['pspnet_r50_d8']['mIoU']}"

    if args.variant == "clean_only":
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"clean_uncompressed": clean_res}, indent=2), encoding="utf-8")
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
        if qk in per_qp and all(m in per_qp[qk].get("backbones", {}) for m in seg_models):
            print(f"[SKIP] Seg/{args.variant} QP={qp} already done.", flush=True)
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
        bb_res = evaluate_seg_models_fp32(seg_models, dec_imgs, gt_masks, device)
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
        print(
            f"[BPG | Seg/{args.variant:17s} | QP={qp:2d}] bpp={bpp_dataset:.4f} | PSNR={psnr_db:.2f}dB | "
            f"DeepLabv3={bb_res['deeplabv3_r50']['mIoU']:.2f}% | PSPNet={bb_res['pspnet_r50_d8']['mIoU']:.2f}% | {tot_dt:.1f}s",
            flush=True,
        )

        bdbr_vs_anchor: Dict[str, Any] = {}
        if anchor_doc is not None:
            anc_pq = anchor_doc.get("per_qp", {})
            for m_name in seg_models:
                anc_r = [anc_pq[str(q)]["bpp"] for q in args.qps if str(q) in anc_pq]
                anc_m = [anc_pq[str(q)]["backbones"][m_name]["mIoU"] for q in args.qps if str(q) in anc_pq]
                tst_r = [per_qp[str(q)]["bpp"] for q in args.qps if str(q) in per_qp]
                tst_m = [per_qp[str(q)]["backbones"][m_name]["mIoU"] for q in args.qps if str(q) in per_qp]
                bdbr_vs_anchor[m_name] = compute_bd_metrics(anc_r, anc_m, tst_r, tst_m)

        payload = {
            "schema_version": 1,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "task": "semantic_segmentation",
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
                "name": "Pascal VOC 2012 val",
                "num_images": len(val_ids),
                "num_classes": 21,
                "metric": "mIoU (0-100 scale, ignore_index=255)",
                "protocol_note": (
                    "Lu et al. (IEEE TCSVT 2024) did not specify the semantic segmentation dataset in the paper PDF; "
                    "standard Pascal VOC 2012 val (1,449 images, 21 classes) is evaluated with both DeepLabv3 (Table IV/Fig. 7h) "
                    "and PSPNet (Fig. 7e legend) sharing identical BPG-compressed images per variant."
                ),
            },
            "backbones": {
                "deeplabv3_r50": {
                    "source": "torchvision.models.segmentation.deeplabv3_resnet50(weights=DEFAULT)",
                    "resize_short": args.deeplab_resize_short,
                },
                "pspnet_r50_d8": {
                    "source": "OpenMMLab MMSegmentation pspnet_r50-d8_512x512_20k_voc12aug (ResNetV1c-50 d8 + PSPHead)",
                    "checkpoint": str(args.pspnet_ckpt),
                    "resize_short": args.pspnet_resize_short,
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
        print(f"\n=== Seg/{args.variant} BDBR vs BPG Anchor ===", flush=True)
        for m_name, bd in payload["bdbr_vs_anchor"].items():
            print(
                f"  {m_name:16s} | PCHIP={bd['bdbr_pchip_pct']}%  Poly3={bd['bdbr_poly3_pct']}%  "
                f"BD-mIoU={bd['bd_metric_pchip']}",
                flush=True,
            )


if __name__ == "__main__":
    main()
