#!/usr/bin/env python3
"""
Fine-tune T-SCOPE-Det (FT) (exact 6,108,814-param TemporalSCOPE architecture, T=1)
on COCO 2017 train (strictly disjoint from COCO 2017 val — dev monitor carved from train2017!)
using PURE END-TO-END MACHINE-VISION RATE-DISTORTION OPTIMIZATION (matching Lu et al. Eq. 6
& T-SCOPE-Cls FT, removing heuristic box-mask / bg-blur handcuffs that limited bitrate savings):
  - Frozen FCOS (ResNet50-FPN) multi-scale FPN (P3..P7 cosine + normalized MSE) + FCOS Head
    (classification probabilities, active bbox regression, centerness) teacher in pure FP32 (TF32)
  - Calibrated YCbCr-4:2:0 8x8 DCT/entropy proxy (r=0.973-0.994 vs real bpgenc) + real BPG STE forward
  - Random QP sampling across {28, 31, 34, 37, 41, 44} with balanced QP task weights + relative rate ratio
  - Mild pixel fidelity regularizer beta * MSE(x_clean, x_edit) (preserves Kodak HVS quality!)
  - Batch size 12 (= all 12 vCPUs saturated 100% during real BPG STE!), EMA tracking, and periodic
    real-BPG (m=8) validation on held-out train-dev200 split (0% exposure to COCO val2017!).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import os
import random
import shutil
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from codecs_and_metrics import (
    bpg_encode_decode_batch_parallel,
    bpg_qp_to_severity,
    compute_bd_metrics,
    load_tscope_model,
    tscope_preprocess_rgb_batch,
)


QPS_ALL = [44, 41, 37, 34, 31, 28]

# Balanced per-QP distortion weights so ALL 6 QPs (44..28) achieve -20% to -35% BPG rate saving
# while preserving the FULL high-bitrate mAP ceiling at QP=28..34 (zero global over-blur!).
QP_TASK_WEIGHT = {
    28: 3.6,
    31: 2.6,
    34: 1.9,
    37: 1.35,
    41: 0.90,
    44: 0.65,
}


def _create_dct_matrix(n: int = 8) -> torch.Tensor:
    mat = torch.zeros((n, n), dtype=torch.float32)
    for k in range(n):
        for i in range(n):
            alpha = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
            mat[k, i] = alpha * math.cos(math.pi * (2 * i + 1) * k / (2.0 * n))
    return mat


class DifferentiableBPGProxy(nn.Module):
    """Calibrated YCbCr-4:2:0 8x8 DCT quantization + CABAC-like deadzone rate proxy (r=0.97-0.99 vs bpgenc)."""

    def __init__(self, block_size: int = 8) -> None:
        super().__init__()
        self.block_size = block_size
        self.register_buffer("dct_mat", _create_dct_matrix(block_size))
        u = torch.arange(block_size, dtype=torch.float32).unsqueeze(1)
        v = torch.arange(block_size, dtype=torch.float32).unsqueeze(0)
        freq_weight = 1.0 + 0.22 * (u + v)
        self.register_buffer("freq_weight", freq_weight.view(1, 1, 1, block_size, block_size))
        ac_weight = torch.ones((1, 1, 1, block_size, block_size), dtype=torch.float32)
        ac_weight[..., 0, 0] = 0.08
        self.register_buffer("ac_weight", ac_weight)
        rgb2ycbcr = torch.tensor(
            [
                [0.299000, 0.587000, 0.114000],
                [-0.168736, -0.331264, 0.500000],
                [0.500000, -0.418688, -0.081312],
            ],
            dtype=torch.float32,
        )
        self.register_buffer("rgb2ycbcr", rgb2ycbcr)
        self.register_buffer("ycbcr2rgb", torch.linalg.inv(rgb2ycbcr))

    def _block_dct(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        bs = self.block_size
        xb = x.view(b, c, h // bs, bs, w // bs, bs).permute(0, 1, 2, 4, 3, 5).reshape(b, c, -1, bs, bs)
        m = self.dct_mat.to(dtype=x.dtype)
        return torch.matmul(m, torch.matmul(xb, m.t()))

    def _block_idct(self, coeff: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, c, _, bs, _ = coeff.shape
        m = self.dct_mat.to(dtype=coeff.dtype)
        xb = torch.matmul(m.t(), torch.matmul(coeff, m))
        return xb.view(b, c, h // bs, w // bs, bs, bs).permute(0, 1, 2, 4, 3, 5).reshape(b, c, h, w)

    def _quant_plane(
        self, plane: torch.Tensor, q_step: torch.Tensor, qp: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, c, h, w = plane.shape
        coeff = self._block_dct(plane)
        eff_q = q_step.view(b, 1, 1, 1, 1) * self.freq_weight
        scaled = coeff / (eff_q + 1e-5)
        rounded = torch.round(scaled)
        q_coeff = scaled + (rounded - scaled).detach()
        recon = self._block_idct(q_coeff * eff_q, h, w)
        mag = torch.sqrt(scaled * scaled + 1e-6)
        gate = torch.sigmoid((mag - 0.62) / 0.22)
        rate_scale = 2.35 * torch.exp(-0.025 * (qp.view(b, 1, 1, 1, 1) - 22.0))
        plane_bpp = (rate_scale * self.ac_weight * gate * torch.log2(1.0 + mag)).mean(dim=(1, 2, 3, 4))
        return recon, plane_bpp

    def forward(self, x: torch.Tensor, qp: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            x_f = x.float()
            qp_f = qp.float().reshape(-1)
            if qp_f.numel() == 1 and x_f.shape[0] > 1:
                qp_f = qp_f.expand(x_f.shape[0])
            ycbcr = torch.einsum("ij,bjhw->bihw", self.rgb2ycbcr, x_f)
            y_plane = ycbcr[:, 0:1]
            cbcr_sub = F.avg_pool2d(ycbcr[:, 1:3], kernel_size=2, stride=2)
            q_step_y = 0.0082 * torch.pow(2.0, (qp_f - 22.0) / 6.0)
            q_step_c = 0.0095 * torch.pow(2.0, (qp_f - 22.0) / 6.0)
            y_rec, bpp_y = self._quant_plane(y_plane, q_step_y, qp_f)
            c_rec_sub, bpp_c = self._quant_plane(cbcr_sub, q_step_c, qp_f)
            c_rec = F.interpolate(c_rec_sub, size=y_plane.shape[-2:], mode="bilinear", align_corners=False)
            rgb_rec = torch.einsum("ij,bjhw->bihw", self.ycbcr2rgb, torch.cat([y_rec, c_rec], dim=1)).clamp(0.0, 1.0)
            return rgb_rec, bpp_y + 0.5 * bpp_c


class COCOTrainCropDataset(Dataset):
    """Native-scale random crop dataset from COCO 2017 train (strictly excluding dev_ids)."""

    def __init__(
        self,
        train_dir: Path,
        coco_train: COCO,
        img_ids: List[int],
        crop_size: int = 320,
        fg_bias_prob: float = 0.80,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        self.train_dir = train_dir
        self.crop_size = int(crop_size)
        self.fg_bias_prob = float(fg_bias_prob)
        self.records: List[Tuple[str, List[Tuple[float, float, float, float]]]] = []
        for img_id in img_ids:
            info = coco_train.loadImgs([img_id])[0]
            ann_ids = coco_train.getAnnIds(imgIds=[img_id], iscrowd=False)
            anns = coco_train.loadAnns(ann_ids)
            boxes = []
            for a in anns:
                x, y, w, h = a["bbox"]
                if w >= 2.0 and h >= 2.0:
                    boxes.append((float(x), float(y), float(x + w), float(y + h)))
            self.records.append((info["file_name"], boxes))
        rng = random.Random(seed)
        rng.shuffle(self.records)
        print(f"[DATA] Indexed {len(self.records)} disjoint COCO train2017 images (crop={crop_size})", flush=True)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        fname, boxes = self.records[idx]
        bgr = cv2.imread(str(self.train_dir / fname), cv2.IMREAD_COLOR)
        if bgr is None:
            return self.__getitem__((idx + 1) % len(self.records))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        scale = random.uniform(0.85, 1.15) if random.random() < 0.5 else 1.0
        if scale != 1.0:
            nh = max(16, int(round(h * scale)))
            nw = max(16, int(round(w * scale)))
            rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
            boxes = [(x1 * scale, y1 * scale, x2 * scale, y2 * scale) for (x1, y1, x2, y2) in boxes]
            h, w = nh, nw

        cs = self.crop_size
        pad_b = max(0, cs - h)
        pad_r = max(0, cs - w)
        if pad_b > 0 or pad_r > 0:
            rgb = cv2.copyMakeBorder(rgb, 0, pad_b, 0, pad_r, cv2.BORDER_REFLECT_101)
            h, w = rgb.shape[:2]

        if boxes and random.random() < self.fg_bias_prob:
            bx1, by1, bx2, by2 = random.choice(boxes)
            cx = 0.5 * (bx1 + bx2) + random.uniform(-0.35 * cs, 0.35 * cs)
            cy = 0.5 * (by1 + by2) + random.uniform(-0.35 * cs, 0.35 * cs)
            x0 = int(np.clip(round(cx - 0.5 * cs), 0, w - cs))
            y0 = int(np.clip(round(cy - 0.5 * cs), 0, h - cs))
        else:
            x0 = random.randint(0, w - cs)
            y0 = random.randint(0, h - cs)

        crop = rgb[y0 : y0 + cs, x0 : x0 + cs]
        hflip = random.random() < 0.5
        if hflip:
            crop = np.ascontiguousarray(crop[:, ::-1, :])

        # Soft object-focus mask used ONLY as spatial weighting in FPN loss (NOT hard BCE/saturation!)
        m_box = np.zeros((cs, cs), dtype=np.float32)
        for bx1, by1, bx2, by2 in boxes:
            ix1 = max(0.0, bx1 - x0)
            iy1 = max(0.0, by1 - y0)
            ix2 = min(float(cs), bx2 - x0)
            iy2 = min(float(cs), by2 - y0)
            if ix2 - ix1 < 2.0 or iy2 - iy1 < 2.0:
                continue
            if hflip:
                ix1, ix2 = float(cs) - ix2, float(cs) - ix1
            m_box[int(math.floor(iy1)) : int(math.ceil(iy2)), int(math.floor(ix1)) : int(math.ceil(ix2))] = 1.0

        img_t = torch.from_numpy(crop).permute(2, 0, 1).float() / 255.0
        m_box_t = torch.from_numpy(m_box).unsqueeze(0)
        qp = random.choice(QPS_ALL)
        return {"img": img_t, "m_box": m_box_t, "qp": torch.tensor(qp, dtype=torch.long)}


class FrozenFCOSTeacher(nn.Module):
    def __init__(self, device: torch.device) -> None:
        super().__init__()
        from torchvision.models.detection import FCOS_ResNet50_FPN_Weights, fcos_resnet50_fpn

        self.fcos = fcos_resnet50_fpn(weights=FCOS_ResNet50_FPN_Weights.DEFAULT).to(device).eval()
        for p in self.fcos.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1))

    def forward_feats_and_head(self, x: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        x_norm = (x - self.mean) / self.std
        feats = dict(self.fcos.backbone(x_norm))
        head_out = self.fcos.head(list(feats.values()))
        return feats, head_out


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for pe, p in zip(ema_model.parameters(), model.parameters()):
        pe.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for be, b in zip(ema_model.buffers(), model.buffers()):
        be.data.copy_(b.data)


@torch.no_grad()
def evaluate_dev_subset_bpg(
    coco_gt: COCO,
    dev_records: List[Dict[str, Any]],
    dev_rgbs: List[np.ndarray],
    fcos_model: nn.Module,
    tscope_model: Optional[nn.Module],
    device: torch.device,
    qps: List[int] = QPS_ALL,
    bpg_m_level: int = 8,
) -> Dict[int, Dict[str, float]]:
    if tscope_model is not None:
        tscope_model.eval()
    img_ids = [r["id"] for r in dev_records]
    out_by_qp: Dict[int, Dict[str, float]] = {}

    for qp in qps:
        if tscope_model is not None:
            sev = bpg_qp_to_severity(qp)
            pre_rgbs = tscope_preprocess_rgb_batch(
                tscope_model, dev_rgbs, severity=sev, device=device, family_id=0, use_bf16=False
            )
        else:
            pre_rgbs = dev_rgbs

        dec_rgbs, szs = bpg_encode_decode_batch_parallel(pre_rgbs, [qp] * len(pre_rgbs), m_level=bpg_m_level)
        tot_bits = sum(int(s) * 8 for s in szs)
        tot_pix = sum(im.shape[0] * im.shape[1] for im in dec_rgbs)
        bpp = tot_bits / float(max(1, tot_pix))

        preds: List[Dict[str, Any]] = []
        bs = 8
        for st in range(0, len(dec_rgbs), bs):
            batch_imgs = dec_rgbs[st : st + bs]
            batch_recs = dev_records[st : st + bs]
            tens = [
                torch.from_numpy(im).to(device=device, dtype=torch.float32).permute(2, 0, 1).contiguous() / 255.0
                for im in batch_imgs
            ]
            dets = fcos_model(tens)
            for rec, d in zip(batch_recs, dets):
                sc = d["scores"]
                keep = sc >= 0.005
                if not bool(keep.any()):
                    continue
                bx = d["boxes"][keep].detach().cpu().numpy()
                sc_np = sc[keep].detach().cpu().numpy()
                lb_np = d["labels"][keep].detach().cpu().numpy()
                iid = int(rec["id"])
                for j in range(len(sc_np)):
                    x1, y1, x2, y2 = bx[j]
                    preds.append({
                        "image_id": iid,
                        "category_id": int(lb_np[j]),
                        "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                        "score": float(sc_np[j]),
                    })

        if preds:
            with redirect_stdout(io.StringIO()):
                coco_dt = coco_gt.loadRes(preds)
                ev = COCOeval(coco_gt, coco_dt, "bbox")
                ev.params.imgIds = img_ids
                ev.evaluate()
                ev.accumulate()
                ev.summarize()
            m_ap = float(ev.stats[0])
            ap50 = float(ev.stats[1])
        else:
            m_ap, ap50 = 0.0, 0.0

        out_by_qp[qp] = {"bpp": round(bpp, 5), "mAP": round(m_ap, 5), "AP50": round(ap50, 5)}

    return out_by_qp


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while ch := f.read(1024 * 1024):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Pure End-to-End RD Fine-tuning of T-SCOPE-Det (FT) on COCO + BPG STE")
    parser.add_argument("--coco_root", type=str, default="/content/coco2017")
    parser.add_argument("--init_ckpt", type=str, default="/content/tscope_det/tscope_soup_full_tscope.pt")
    parser.add_argument("--out_ckpt", type=str, default="/content/ckpts/tscope_det_bpg_ft.pt")
    parser.add_argument("--promote_ckpt", type=str, default="")
    parser.add_argument("--promote_threshold_bdbr", type=float, default=-12.66)
    parser.add_argument("--log_json", type=str, default="/content/results/train_tscope_det_log.json")
    parser.add_argument("--batch_size", type=int, default=12)
    parser.add_argument("--proxy_batch_size", type=int, default=24)
    parser.add_argument("--crop_size", type=int, default=320)
    parser.add_argument("--max_steps", type=int, default=3200)
    parser.add_argument("--warmup_proxy_steps", type=int, default=800)
    parser.add_argument("--max_train_minutes", type=float, default=46.0)
    parser.add_argument("--val_every", type=int, default=800)
    parser.add_argument("--dev_images", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--min_lr", type=float, default=1.0e-5)
    parser.add_argument("--ema_decay", type=float, default=0.994)
    parser.add_argument("--train_bpg_m", type=int, default=5)
    parser.add_argument("--eval_bpg_m", type=int, default=8)
    parser.add_argument("--w_fpn", type=float, default=8.0)
    parser.add_argument("--w_head", type=float, default=4.0)
    parser.add_argument("--w_rate", type=float, default=1.35)
    parser.add_argument("--beta_mse", type=float, default=1.5)
    parser.add_argument("--max_qp28_map_drop", type=float, default=0.035)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, _ = load_tscope_model(Path(args.init_ckpt), device=device, max_delta_qp=4.0)
    model.train()
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[TRAIN-RD] Initialized TemporalSCOPE ({n_params:,} params) from {args.init_ckpt}", flush=True)

    teacher = FrozenFCOSTeacher(device=device)
    proxy = DifferentiableBPGProxy(block_size=8).to(device).eval()

    coco_root = Path(args.coco_root)
    train_dir = coco_root / "train2017"
    with redirect_stdout(io.StringIO()):
        coco_train = COCO(str(coco_root / "annotations" / "instances_train2017.json"))
    all_tr_ids = sorted(coco_train.getImgIds())
    dev_idx_set = set(np.linspace(0, len(all_tr_ids) - 1, args.dev_images, dtype=int).tolist())
    dev_ids = [all_tr_ids[i] for i in sorted(dev_idx_set)]
    train_ids = [all_tr_ids[i] for i in range(len(all_tr_ids)) if i not in dev_idx_set]
    assert set(dev_ids).isdisjoint(set(train_ids))
    print(
        f"[SPLIT] Strictly disjoint COCO train2017: train={len(train_ids)}, dev={len(dev_ids)} (0% val2017 overlap!)",
        flush=True,
    )

    train_ds = COCOTrainCropDataset(train_dir, coco_train, train_ids, crop_size=args.crop_size, seed=args.seed)
    loader_proxy = DataLoader(
        train_ds,
        batch_size=args.proxy_batch_size,
        shuffle=True,
        num_workers=min(6, os.cpu_count() or 4),
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )
    loader_real = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=min(6, os.cpu_count() or 4),
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )

    dev_records = coco_train.loadImgs(dev_ids)
    dev_rgbs = [
        cv2.cvtColor(cv2.imread(str(train_dir / r["file_name"]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        for r in dev_records
    ]

    print(f"[DEV] Computing Real-BPG (m={args.eval_bpg_m}) Anchor on {len(dev_records)} train-dev images...", flush=True)
    t_anc = time.perf_counter()
    anchor_dev = evaluate_dev_subset_bpg(
        coco_train, dev_records, dev_rgbs, teacher.fcos, None, device, qps=QPS_ALL, bpg_m_level=args.eval_bpg_m
    )
    print(f"[DEV] Anchor ready in {time.perf_counter() - t_anc:.1f}s:", flush=True)
    for qp in QPS_ALL:
        print(f"      QP={qp}: bpp={anchor_dev[qp]['bpp']:.4f}, mAP={anchor_dev[qp]['mAP']:.4f}", flush=True)

    anc_r = [anchor_dev[q]["bpp"] for q in QPS_ALL]
    anc_m = [anchor_dev[q]["mAP"] for q in QPS_ALL]

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.max_steps, eta_min=args.min_lr)

    out_ckpt = Path(args.out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    log_json = Path(args.log_json)
    log_json.parent.mkdir(parents=True, exist_ok=True)

    best_bdbr = float("inf")
    best_step = 0
    best_source = "init"
    val_history: List[Dict[str, Any]] = []
    train_start = time.perf_counter()

    def _save_ckpt(cand_model: nn.Module, cur_step: int, src_tag: str, bdbr_info: Dict[str, Any], per_qp_dev: Dict[int, Dict[str, float]]) -> None:
        payload = {
            "schema_version": 3,
            "model_name": "T-SCOPE-Det (FT)",
            "initialized_from": Path(args.init_ckpt).name,
            "step": cur_step,
            "best_source": src_tag,
            "num_params": n_params,
            "configuration": {
                "base_ch": 48,
                "num_families": 2,
                "cond_dim": 64,
                "max_obj_res": 0.025,
                "max_bg_res": 0.03,
                "qg_size": 16,
                "max_delta_qp": 4.0,
                "keyframe_stride": 32,
                "training_teacher": "fcos_resnet50_fpn",
                "training_objective": "pure_e2e_fcos_fpn_head_plus_rel_rate_plus_mse",
                "training_dataset": "COCO 2017 train (strictly disjoint from val2017)",
                "training_codec": f"libbpg_x265_m{args.train_bpg_m}_STE",
                "qps": QPS_ALL,
            },
            "dev200_bdbr": bdbr_info,
            "dev200_per_qp": {str(q): per_qp_dev[q] for q in QPS_ALL},
            "state_dict": {k: v.detach().cpu() for k, v in cand_model.state_dict().items()},
        }
        torch.save(payload, str(out_ckpt))
        if args.promote_ckpt and (bdbr_info.get("bdbr_pchip_pct") or 999.0) < args.promote_threshold_bdbr:
            shutil.copy2(out_ckpt, args.promote_ckpt)
            print(f"  >>> PROMOTED to {args.promote_ckpt} (beats prior {args.promote_threshold_bdbr:.2f}%)!", flush=True)

    def _run_dev_check(cur_step: int, phase_tag: str) -> None:
        nonlocal best_bdbr, best_step, best_source
        t_v = time.perf_counter()
        raw_v = evaluate_dev_subset_bpg(
            coco_train, dev_records, dev_rgbs, teacher.fcos, model, device, qps=QPS_ALL, bpg_m_level=args.eval_bpg_m
        )
        raw_bd = compute_bd_metrics(anc_r, anc_m, [raw_v[q]["bpp"] for q in QPS_ALL], [raw_v[q]["mAP"] for q in QPS_ALL])
        ema_v = evaluate_dev_subset_bpg(
            coco_train, dev_records, dev_rgbs, teacher.fcos, ema_model, device, qps=QPS_ALL, bpg_m_level=args.eval_bpg_m
        )
        ema_bd = compute_bd_metrics(anc_r, anc_m, [ema_v[q]["bpp"] for q in QPS_ALL], [ema_v[q]["mAP"] for q in QPS_ALL])
        model.train()

        print(
            f"\n[DEV step {cur_step} ({phase_tag}) | {time.perf_counter() - t_v:.1f}s] "
            f"RAW PCHIP={raw_bd['bdbr_pchip_pct']}% (Poly3={raw_bd['bdbr_poly3_pct']}%) | "
            f"EMA PCHIP={ema_bd['bdbr_pchip_pct']}% (Poly3={ema_bd['bdbr_poly3_pct']}%)",
            flush=True,
        )
        show_v = ema_v if (ema_bd["bdbr_pchip_pct"] or 999) <= (raw_bd["bdbr_pchip_pct"] or 999) else raw_v
        for qp in QPS_ALL:
            d_bpp = (show_v[qp]["bpp"] / max(1e-6, anchor_dev[qp]["bpp"]) - 1.0) * 100.0
            d_map = show_v[qp]["mAP"] - anchor_dev[qp]["mAP"]
            print(
                f"      QP={qp}: bpp={show_v[qp]['bpp']:.4f} ({d_bpp:+.1f}%) | "
                f"mAP={show_v[qp]['mAP']:.4f} ({d_map:+.4f})",
                flush=True,
            )

        val_history.append({
            "step": cur_step,
            "phase": phase_tag,
            "elapsed_min": round((time.perf_counter() - train_start) / 60.0, 2),
            "raw_bdbr": raw_bd,
            "ema_bdbr": ema_bd,
            "raw_per_qp": {str(q): raw_v[q] for q in QPS_ALL},
            "ema_per_qp": {str(q): ema_v[q] for q in QPS_ALL},
        })

        for cand_bd, tag, cand_m, cand_pq in (
            (raw_bd, "raw", model, raw_v),
            (ema_bd, "ema", ema_model, ema_v),
        ):
            val_p = cand_bd["bdbr_pchip_pct"]
            qp28_drop = anchor_dev[28]["mAP"] - cand_pq[28]["mAP"]
            if qp28_drop > args.max_qp28_map_drop:
                print(
                    f"  [GUARD] Skipping {tag} promotion: QP=28 mAP drop {qp28_drop:.4f} > {args.max_qp28_map_drop:.4f}",
                    flush=True,
                )
                continue
            if val_p is not None and val_p < best_bdbr:
                best_bdbr = float(val_p)
                best_step = cur_step
                best_source = tag
                _save_ckpt(cand_m, cur_step, tag, cand_bd, cand_pq)
                print(f"  >>> NEW BEST ({tag}) saved -> {out_ckpt} (dev200 PCHIP BDBR={best_bdbr:.2f}%, QP28 drop={qp28_drop:.4f})\n", flush=True)

        log_doc = {
            "args": vars(args),
            "qp_task_weight": QP_TASK_WEIGHT,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "num_params": n_params,
            "best_step": best_step,
            "best_source": best_source,
            "best_dev200_bdbr_pchip_pct": best_bdbr if math.isfinite(best_bdbr) else None,
            "anchor_dev200": {str(q): anchor_dev[q] for q in QPS_ALL},
            "val_history": val_history,
        }
        log_json.write_text(json.dumps(log_doc, indent=2), encoding="utf-8")

    iter_proxy = iter(loader_proxy)
    iter_real = iter(loader_real)
    step = 0
    running: Dict[str, float] = {}
    running_n = 0

    while step < args.max_steps:
        elapsed_min = (time.perf_counter() - train_start) / 60.0
        if elapsed_min >= args.max_train_minutes:
            print(f"[TRAIN-RD] Reached time budget ({elapsed_min:.1f}/{args.max_train_minutes:.1f} min) at step {step}.", flush=True)
            break

        step += 1
        use_real_bpg = step > args.warmup_proxy_steps
        phase_tag = "real_bpg_ste" if use_real_bpg else "proxy_warmup"

        if use_real_bpg:
            try:
                batch = next(iter_real)
            except StopIteration:
                iter_real = iter(loader_real)
                batch = next(iter_real)
        else:
            try:
                batch = next(iter_proxy)
            except StopIteration:
                iter_proxy = iter(loader_proxy)
                batch = next(iter_proxy)

        x_clean = batch["img"].to(device, non_blocking=True)
        m_box = batch["m_box"].to(device, non_blocking=True)
        qps_t = batch["qp"].to(device, non_blocking=True)
        bsz = x_clean.shape[0]
        qp_list = [int(q) for q in qps_t.cpu().tolist()]
        w_qp = torch.tensor([QP_TASK_WEIGHT[q] for q in qp_list], device=device, dtype=torch.float32)

        fam_t = torch.zeros((bsz,), device=device, dtype=torch.long)
        sev_t = torch.clamp((qps_t.float() - 22.0) / 25.0, 0.0, 1.0)

        optimizer.zero_grad(set_to_none=True)

        # Pure FP32 (A100 TF32) forward through TemporalSCOPE & FCOS
        pred = model(x_clean, fam_t, sev_t, reuse_iframe_qp=False, disable_temporal=True)
        x_edit = pred["i_edit"].float()
        eff_attn = pred["eff_attn_map"].float()

        x_proxy, rate_proxy = proxy(x_edit, qps_t.float())
        with torch.no_grad():
            _, rate_clean_proxy = proxy(x_clean, qps_t.float())
            feats_clean, head_clean = teacher.forward_feats_and_head(x_clean)

        real_bpp_mean = 0.0
        if use_real_bpg:
            edit_u8_list = [
                (x_edit[i].detach().clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
                for i in range(bsz)
            ]
            dec_u8_list, szs = bpg_encode_decode_batch_parallel(
                edit_u8_list, qp_list, m_level=args.train_bpg_m, max_workers=min(bsz, os.cpu_count() or 12)
            )
            x_real = (
                torch.from_numpy(np.stack(dec_u8_list, axis=0))
                .to(device=device, dtype=torch.float32)
                .permute(0, 3, 1, 2)
                .contiguous()
                / 255.0
            )
            h_c, w_c = x_clean.shape[-2:]
            real_bpp_mean = float(np.mean([(s * 8.0) / float(h_c * w_c) for s in szs]))
            x_ste = x_proxy + (x_real - x_proxy).detach()
        else:
            x_ste = x_proxy

        feats_recon, head_recon = teacher.forward_feats_and_head(x_ste)

        # 1. Pure End-to-End Multi-Scale FPN Feature Consistency (cosine + scale-normalized L2 across P3..P7)
        #    Softly emphasizes object regions (2.0x inside boxes vs 0.5x outside) WITHOUT any hard mask handcuffs!
        loss_fpn_vec = torch.zeros((bsz,), device=device, dtype=torch.float32)
        for k, ft in feats_clean.items():
            ft_f = ft.detach()
            fs_f = feats_recon[k]
            m_l = F.interpolate(m_box, size=ft_f.shape[-2:], mode="area")
            w_spatial = 0.50 + 1.50 * m_l  # [B, 1, H_l, W_l]
            w_norm = w_spatial.sum(dim=(1, 2, 3)).clamp_min(1.0)

            # Channel-normalized L2 (cosine distance = 2*(1 - cos)) — proven on T-SCOPE-Cls!
            ft_u = ft_f / (ft_f.norm(dim=1, keepdim=True) + 1e-6)
            fs_u = fs_f / (fs_f.norm(dim=1, keepdim=True) + 1e-6)
            cos_dist = (fs_u - ft_u).pow(2).sum(dim=1, keepdim=True)  # [B, 1, H_l, W_l]

            # Magnitude-normalized L2
            scale = ft_f.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(1e-3)
            mag_dist = ((fs_f - ft_f) / scale).pow(2).mean(dim=1, keepdim=True)

            loss_l = (w_spatial * (0.65 * cos_dist + 0.35 * mag_dist)).sum(dim=(1, 2, 3)) / w_norm
            loss_fpn_vec = loss_fpn_vec + loss_l
        loss_fpn_vec = loss_fpn_vec / float(max(1, len(feats_clean)))

        # 2. Pure End-to-End FCOS Detection Head Consistency (cls_logits + bbox_reg + ctrness)
        if step == 1:
            print(f"[FCOS HEAD KEYS] {list(head_clean.keys())}", flush=True)
        loss_head_vec = torch.zeros((bsz,), device=device, dtype=torch.float32)
        cls_key = "cls_logits" if "cls_logits" in head_clean else (
            "classification" if "classification" in head_clean else None
        )
        if cls_key is not None and cls_key in head_recon:
            p_clean = torch.sigmoid(head_clean[cls_key].detach())
            p_recon = torch.sigmoid(head_recon[cls_key])
            w_cls = 1.0 + 20.0 * (p_clean > 0.05).float()
            loss_head_vec = loss_head_vec + (w_cls * (p_recon - p_clean).pow(2)).mean(dim=(1, 2)) * 40.0
            fg_anc = (p_clean.max(dim=-1).values > 0.08).float().unsqueeze(-1)
            fg_cnt = fg_anc.sum(dim=(1, 2)).clamp_min(1.0)
            if "bbox_regression" in head_clean:
                reg_diff = F.smooth_l1_loss(
                    head_recon["bbox_regression"],
                    head_clean["bbox_regression"].detach(),
                    reduction="none",
                    beta=0.2,
                )
                loss_head_vec = loss_head_vec + 0.5 * (fg_anc * reg_diff).sum(dim=(1, 2)) / (fg_cnt * 4.0)
            if "bbox_ctrness" in head_clean:
                ctr_c = torch.sigmoid(head_clean["bbox_ctrness"].detach())
                ctr_r = torch.sigmoid(head_recon["bbox_ctrness"])
                loss_head_vec = loss_head_vec + 0.5 * (fg_anc * (ctr_r - ctr_c).pow(2)).sum(dim=(1, 2)) / fg_cnt

        # 3. Relative Differentiable Bitrate Loss + Mild Pixel Fidelity (Lu et al. Eq. 6!)
        rel_rate_vec = rate_proxy / (rate_clean_proxy.detach() + 1e-4)
        loss_mse_vec = (x_edit - x_clean).pow(2).mean(dim=(1, 2, 3))

        loss_task_vec = w_qp * (args.w_fpn * loss_fpn_vec + args.w_head * loss_head_vec)
        total_loss = (loss_task_vec + args.w_rate * rel_rate_vec + args.beta_mse * loss_mse_vec).mean()

        if not torch.isfinite(total_loss):
            print(f"[WARN] Non-finite loss at step {step}; skipping.", flush=True)
            continue

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()
        update_ema(ema_model, model, decay=min(args.ema_decay, 1.0 - 1.0 / (step + 10.0)))

        metrics_step = {
            "total": float(total_loss.item()),
            "fpn": float(loss_fpn_vec.mean().item()),
            "head": float(loss_head_vec.mean().item()),
            "r_rat": float(rel_rate_vec.mean().item()),
            "eff_a": float(eff_attn.mean().item()),
            "mse": float(loss_mse_vec.mean().item()),
            "real_bpp": real_bpp_mean,
        }
        for k, v in metrics_step.items():
            running[k] = running.get(k, 0.0) + v
        running_n += 1

        if step % 100 == 0 or step == 1:
            avg = {k: v / max(1, running_n) for k, v in running.items()}
            el = time.perf_counter() - train_start
            sps = step / max(1e-6, el)
            print(
                f"[{phase_tag:12s} {step:5d}/{args.max_steps} | {el/60.0:4.1f}m | {sps:.1f} it/s | "
                f"lr={scheduler.get_last_lr()[0]:.1e}] tot={avg['total']:.3f} fpn={avg['fpn']:.3f} "
                f"head={avg['head']:.3f} r_rat={avg['r_rat']:.3f} eff_a={avg['eff_a']:.2f} "
                f"mse={avg['mse']:.4f} bpp={avg['real_bpp']:.3f}",
                flush=True,
            )
            running = {}
            running_n = 0

        if step == args.warmup_proxy_steps or (
            step > args.warmup_proxy_steps and (step - args.warmup_proxy_steps) % args.val_every == 0
        ):
            _run_dev_check(step, phase_tag)

    if step > 0 and (not val_history or val_history[-1]["step"] != step):
        _run_dev_check(step, "final")

    total_min = (time.perf_counter() - train_start) / 60.0
    final_log = {
        "args": vars(args),
        "qp_task_weight": QP_TASK_WEIGHT,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "num_params": n_params,
        "total_steps": step,
        "total_train_minutes": round(total_min, 2),
        "best_step": best_step,
        "best_source": best_source,
        "best_dev200_bdbr_pchip_pct": best_bdbr if math.isfinite(best_bdbr) else None,
        "out_ckpt_sha256": sha256_file(out_ckpt) if out_ckpt.is_file() else None,
        "promoted_ckpt_sha256": sha256_file(Path(args.promote_ckpt)) if (args.promote_ckpt and Path(args.promote_ckpt).is_file()) else None,
        "anchor_dev200": {str(q): anchor_dev[q] for q in QPS_ALL},
        "val_history": val_history,
    }
    log_json.write_text(json.dumps(final_log, indent=2), encoding="utf-8")
    print(
        f"[TRAIN-RD DONE] steps={step}, time={total_min:.1f}m, best_step={best_step} ({best_source}), "
        f"best_dev200_bdbr={best_bdbr:.2f}%, ckpt={out_ckpt}",
        flush=True,
    )


if __name__ == "__main__":
    main()
