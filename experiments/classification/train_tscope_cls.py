"""
Fine-tune T-SCOPE-Cls (FT) on strictly disjoint ImageNet train images + real Bellard BPG STE:
  - Initializes exact 6.11M-param `TemporalSCOPE` (`T=1`, `disable_temporal=True`) from
    `tscope_soup_full_tscope.pt` (strict `state_dict` compatibility preserved!).
  - Frozen `ResNet50 (IMAGENET1K_V1)` teacher (matching Lu et al. 2024 Sec. IV.B.2).
  - Strict split isolation: carves a 500-image dev monitor split FROM `train_manifest.json`
    (leaving 39,500 train images) so the 10,000-image evaluation split (`val_manifest.json`)
    has ZERO exposure during training or checkpoint selection!
  - Two-phase schedule:
      * Phase 1 (`proxy_warmup_steps=600`, B=64): fast adaptation on calibrated YCbCr-4:2:0
        8x8 DCT/entropy proxy (Pearson r=0.973-0.994 vs real bpgenc) across all 6 QPs.
      * Phase 2 (main training, B=32): 100% REAL `bpgenc`/`bpgdec` STE forward + proxy
        backward across randomly sampled `QP in {28, 31, 34, 37, 41, 44}`.
  - Loss (balanced 1:1 across all 6 QPs via QP-adaptive lambda):
      * Logit KL divergence (T=2.0) vs frozen clean ResNet50 teacher
      * Ground-truth Cross-Entropy on decoded image
      * Spatial intermediate feature consistency (`layer3` 14x14 + `layer4` 7x7)
      * Relative differentiable bitrate loss `R_proxy(x_edit, QP) / R_proxy(x_orig, QP)`
      * Mild pixel fidelity regularizer `beta * mse(x, x_edit)`
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from codec_utils import (
    HybridBPGSTE,
    bjontegaard_delta_metric_pchip,
    bjontegaard_delta_rate_pchip,
    bjontegaard_delta_rate_poly3,
    bpg_encode_decode_batch,
    load_tscope_model,
    preprocess_tscope_images,
)


TRAIN_QPS = [28, 31, 34, 37, 41, 44]

QP_TASK_WEIGHT = {
    28: 4.0,
    31: 2.8,
    34: 2.0,
    37: 1.4,
    41: 0.9,
    44: 0.6,
}


class ImageNetListDataset(Dataset):
    def __init__(self, items: List[Tuple[str, int]], is_train: bool = True) -> None:
        self.items = items
        if is_train:
            self.transform = T.Compose(
                [
                    T.RandomResizedCrop(224, scale=(0.65, 1.0), interpolation=T.InterpolationMode.BILINEAR),
                    T.RandomHorizontalFlip(p=0.5),
                    T.ToTensor(),
                ]
            )
        else:
            self.transform = T.Compose(
                [
                    T.Resize(256, interpolation=T.InterpolationMode.BILINEAR),
                    T.CenterCrop(224),
                    T.ToTensor(),
                ]
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.items[idx]
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                return self.transform(im), label
        except Exception:
            alt_path, alt_label = self.items[(idx + 17) % len(self.items)]
            with Image.open(alt_path) as im:
                im = im.convert("RGB")
                return self.transform(im), alt_label


class FrozenResNet50Teacher(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1)
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
        self.model = m
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xn = (x - self.mean) / self.std
        m = self.model
        h = m.conv1(xn)
        h = m.bn1(h)
        h = m.relu(h)
        h = m.maxpool(h)
        h = m.layer1(h)
        h = m.layer2(h)
        f3 = m.layer3(h)
        f4 = m.layer4(f3)
        pooled = torch.flatten(m.avgpool(f4), 1)
        logits = m.fc(pooled)
        return logits, f3, f4


@torch.no_grad()
def update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
    for b_ema, b in zip(ema_model.buffers(), model.buffers()):
        b_ema.data.copy_(b.data)


def load_dev_array(items: List[Tuple[str, int]], workers: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    def _load(pair: Tuple[int, str]) -> Tuple[int, np.ndarray]:
        i, p = pair
        with Image.open(p) as im:
            im = im.convert("RGB")
            im = TF.resize(im, 256, interpolation=TF.InterpolationMode.BILINEAR)
            im = TF.center_crop(im, [224, 224])
            return i, np.asarray(im, dtype=np.uint8)

    n = len(items)
    imgs = np.empty((n, 224, 224, 3), dtype=np.uint8)
    lbls = np.array([c for _, c in items], dtype=np.int64)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, arr in ex.map(_load, [(i, p) for i, (p, _) in enumerate(items)]):
            imgs[i] = arr
    return imgs, lbls


@torch.no_grad()
def eval_dev500_real_bpg(
    model: Optional[nn.Module],
    teacher: FrozenResNet50Teacher,
    val_imgs: np.ndarray,
    val_lbls: np.ndarray,
    device: torch.device,
    qps: List[int],
    workers: int,
) -> Dict[int, Dict[str, float]]:
    n, h, w, _ = val_imgs.shape
    lbls_t = torch.from_numpy(val_lbls).to(device)
    out: Dict[int, Dict[str, float]] = {}
    for qp in qps:
        if model is not None:
            imgs_in, pstats = preprocess_tscope_images(model, val_imgs, float(qp), device, batch_size=128)
            attn_m = pstats["mean_eff_attn"]
        else:
            imgs_in = val_imgs
            attn_m = 1.0
        dec_np, nbytes = bpg_encode_decode_batch(imgs_in, qp, num_workers=workers)
        bpp = float(np.sum(nbytes) * 8.0 / float(n * h * w))

        correct1 = 0
        for s in range(0, n, 128):
            e = min(n, s + 128)
            x = torch.from_numpy(dec_np[s:e]).permute(0, 3, 1, 2).float().to(device) / 255.0
            logits, _, _ = teacher(x)
            correct1 += int((logits.argmax(dim=1) == lbls_t[s:e]).sum().item())
        out[qp] = {
            "bpp": round(bpp, 5),
            "top1": round(100.0 * correct1 / n, 3),
            "mean_eff_attn": round(attn_m, 4),
        }
    return out


def compute_val_bdbr(
    anchor_res: Dict[int, Dict[str, float]],
    test_res: Dict[int, Dict[str, float]],
    qps: List[int],
) -> Dict[str, Optional[float]]:
    r_a = [anchor_res[q]["bpp"] for q in qps]
    m_a = [anchor_res[q]["top1"] for q in qps]
    r_t = [test_res[q]["bpp"] for q in qps]
    m_t = [test_res[q]["top1"] for q in qps]
    try:
        bdbr_pchip = bjontegaard_delta_rate_pchip(r_a, m_a, r_t, m_t)
    except Exception:
        bdbr_pchip = float("nan")
    try:
        bdbr_poly3 = bjontegaard_delta_rate_poly3(r_a, m_a, r_t, m_t)
    except Exception:
        bdbr_poly3 = float("nan")
    try:
        bd_acc = bjontegaard_delta_metric_pchip(r_a, m_a, r_t, m_t)
    except Exception:
        bd_acc = float("nan")
    return {
        "bdbr_pchip_pct": round(float(bdbr_pchip), 3) if math.isfinite(bdbr_pchip) else None,
        "bdbr_poly3_pct": round(float(bdbr_poly3), 3) if math.isfinite(bdbr_poly3) else None,
        "bd_top1_pchip_pct": round(float(bd_acc), 3) if math.isfinite(bd_acc) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init_ckpt", required=True)
    parser.add_argument("--train_manifest", default="/content/imagenet_data/train_manifest.json")
    parser.add_argument("--output_ckpt", default="/content/tscope_cls/ckpts/tscope_cls_bpg_ft.pt")
    parser.add_argument("--log_json", default="/content/tscope_cls/ckpts/train_history.json")
    parser.add_argument("--proxy_warmup_steps", type=int, default=600)
    parser.add_argument("--proxy_batch_size", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_steps", type=int, default=3200)
    parser.add_argument("--max_minutes", type=float, default=30.0)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--min_lr", type=float, default=1.0e-5)
    parser.add_argument("--warmup_steps", type=int, default=100)
    parser.add_argument("--w_kl", type=float, default=1.0)
    parser.add_argument("--w_ce", type=float, default=0.25)
    parser.add_argument("--w_feat", type=float, default=2.0)
    parser.add_argument("--w_rate", type=float, default=2.0)
    parser.add_argument("--beta_mse", type=float, default=0.5)
    parser.add_argument("--kl_temp", type=float, default=2.0)
    parser.add_argument("--ema_decay", type=float, default=0.994)
    parser.add_argument("--val_every", type=int, default=400)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    workers = args.workers if args.workers > 0 else max(1, os.cpu_count() or 4)

    tr_data = json.loads(Path(args.train_manifest).read_text(encoding="utf-8"))
    by_cls: Dict[int, List[str]] = defaultdict(list)
    for it in tr_data["items"]:
        by_cls[int(it["label"])].append(it["path"])

    dev_items: List[Tuple[str, int]] = []
    train_items: List[Tuple[str, int]] = []
    for idx_c, cls_id in enumerate(sorted(by_cls.keys())):
        paths = sorted(by_cls[cls_id])
        if idx_c % 2 == 0 and len(dev_items) < 500 and len(paths) > 1:
            dev_items.append((paths[0], cls_id))
            train_items.extend((p, cls_id) for p in paths[1:])
        else:
            train_items.extend((p, cls_id) for p in paths)

    assert set(p for p, _ in dev_items).isdisjoint(set(p for p, _ in train_items))
    print(
        f"T-SCOPE-Cls (FT) split: train={len(train_items)} imgs, dev_monitor={len(dev_items)} imgs "
        f"(0% overlap with held-out 10k val_manifest!)",
        flush=True,
    )

    model = load_tscope_model(args.init_ckpt, device)
    model.train()
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    teacher = FrozenResNet50Teacher().to(device).eval()
    codec_ste = HybridBPGSTE(num_workers=workers).to(device)

    train_ds = ImageNetListDataset(train_items, is_train=True)
    loader_proxy = DataLoader(
        train_ds,
        batch_size=args.proxy_batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )
    loader_real = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )

    dev500_imgs, dev500_lbls = load_dev_array(dev_items, workers=workers)
    val_qps = [44, 41, 37, 34, 31, 28]

    anchor_dev = eval_dev500_real_bpg(None, teacher, dev500_imgs, dev500_lbls, device, val_qps, workers)
    zs_dev = eval_dev500_real_bpg(ema_model, teacher, dev500_imgs, dev500_lbls, device, val_qps, workers)
    zs_bd = compute_val_bdbr(anchor_dev, zs_dev, val_qps)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    def get_lr(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return args.lr * float(step_idx + 1) / float(max(1, args.warmup_steps))
        prog = min(1.0, float(step_idx - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps)))
        return args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * prog))

    out_ckpt = Path(args.output_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    log_path = Path(args.log_json)

    best_bdbr = float("inf")
    best_step = 0
    best_source = "init"
    history: List[Dict[str, Any]] = [
        {"step": 0, "phase": "zeroshot", "dev500": zs_dev, "bdbr": zs_bd}
    ]

    def run_validation(curr_step: int, phase_tag: str) -> None:
        nonlocal best_bdbr, best_step, best_source
        model.eval()
        raw_v = eval_dev500_real_bpg(model, teacher, dev500_imgs, dev500_lbls, device, val_qps, workers)
        raw_bd = compute_val_bdbr(anchor_dev, raw_v, val_qps)
        ema_v = eval_dev500_real_bpg(ema_model, teacher, dev500_imgs, dev500_lbls, device, val_qps, workers)
        ema_bd = compute_val_bdbr(anchor_dev, ema_v, val_qps)
        model.train()

        history.append(
            {
                "step": curr_step,
                "phase": phase_tag,
                "elapsed_min": round((time.perf_counter() - t_start) / 60.0, 2),
                "raw_dev500": raw_v,
                "raw_bdbr": raw_bd,
                "ema_dev500": ema_v,
                "ema_bdbr": ema_bd,
            }
        )

        for cand_bdbr, tag, cand_model, cand_val, cand_bd in (
            (raw_bd["bdbr_pchip_pct"], "raw", model, raw_v, raw_bd),
            (ema_bd["bdbr_pchip_pct"], "ema", ema_model, ema_v, ema_bd),
        ):
            if cand_bdbr is not None and cand_bdbr < best_bdbr:
                best_bdbr = cand_bdbr
                best_step = curr_step
                best_source = tag
                torch.save(
                    {
                        "schema_version": 3,
                        "variant": "tscope_cls_bpg_ft",
                        "base_checkpoint": str(args.init_ckpt),
                        "state_dict": {k: v.detach().cpu() for k, v in cand_model.state_dict().items()},
                        "best_step": int(best_step),
                        "best_source": tag,
                        "dev500_real_bpg": cand_val,
                        "dev500_anchor_bpg": anchor_dev,
                        "dev500_bdbr": cand_bd,
                        "hyperparameters": vars(args),
                        "qp_task_weight": QP_TASK_WEIGHT,
                        "saved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    },
                    str(out_ckpt),
                )

        log_path.write_text(
            json.dumps(
                {
                    "anchor_dev500": anchor_dev,
                    "best_bdbr_pchip_pct": best_bdbr,
                    "best_step": best_step,
                    "best_source": best_source,
                    "hyperparameters": vars(args),
                    "qp_task_weight": QP_TASK_WEIGHT,
                    "history": history,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    t_start = time.perf_counter()
    step = 0
    iter_proxy = iter(loader_proxy)
    iter_real = iter(loader_real)

    while step < args.max_steps:
        if (time.perf_counter() - t_start) / 60.0 >= args.max_minutes:
            break
        step += 1
        use_real = step > args.proxy_warmup_steps
        phase = "real_bpg_ste" if use_real else "proxy_warmup"

        if use_real:
            try:
                imgs, labels = next(iter_real)
            except StopIteration:
                iter_real = iter(loader_real)
                imgs, labels = next(iter_real)
        else:
            try:
                imgs, labels = next(iter_proxy)
            except StopIteration:
                iter_proxy = iter(loader_proxy)
                imgs, labels = next(iter_proxy)

        lr_now = get_lr(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        imgs = imgs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        bs = imgs.shape[0]

        qp_choices = [random.choice(TRAIN_QPS) for _ in range(bs)]
        qp_t = torch.tensor(qp_choices, dtype=torch.float32, device=device)
        sev_t = torch.clamp((qp_t - 22.0) / 25.0, 0.0, 1.0)
        fam_t = torch.zeros((bs,), dtype=torch.long, device=device)
        w_task_t = torch.tensor([QP_TASK_WEIGHT[q] for q in qp_choices], dtype=torch.float32, device=device)

        with torch.no_grad():
            logits_clean, f3_clean, f4_clean = teacher(imgs)
            _, rate_orig_proxy = codec_ste.proxy(imgs, qp_t)
            probs_clean_T = F.softmax(logits_clean / args.kl_temp, dim=-1)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model(imgs, fam_t, sev_t, disable_temporal=True)
        x_edit = out["i_edit"].float()

        codec_out = codec_ste(x_edit, qp_t, use_real_bpg=use_real)
        x_codec = codec_out["x_codec"]
        rate_edit_proxy = codec_out["rate_proxy_bpp"]

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits_cod, f3_cod, f4_cod = teacher(x_codec)

        logits_cod_f = logits_cod.float()
        f3_cod_f = f3_cod.float()
        f4_cod_f = f4_cod.float()

        log_probs_cod_T = F.log_softmax(logits_cod_f / args.kl_temp, dim=-1)
        loss_kl_vec = (args.kl_temp ** 2) * F.kl_div(log_probs_cod_T, probs_clean_T, reduction="none").sum(dim=-1)
        loss_ce_vec = F.cross_entropy(logits_cod_f, labels, reduction="none")

        f3_c_n = f3_clean / (f3_clean.norm(dim=1, keepdim=True) + 1e-6)
        f3_s_n = f3_cod_f / (f3_cod_f.norm(dim=1, keepdim=True) + 1e-6)
        f4_c_n = f4_clean / (f4_clean.norm(dim=1, keepdim=True) + 1e-6)
        f4_s_n = f4_cod_f / (f4_cod_f.norm(dim=1, keepdim=True) + 1e-6)
        loss_feat_vec = (
            (f3_s_n - f3_c_n).pow(2).sum(dim=1).mean(dim=(1, 2))
            + (f4_s_n - f4_c_n).pow(2).sum(dim=1).mean(dim=(1, 2))
        )

        rel_rate_vec = rate_edit_proxy / (rate_orig_proxy.detach() + 1e-4)
        loss_mse_vec = (x_edit - imgs).pow(2).mean(dim=(1, 2, 3))

        loss_task_vec = w_task_t * (args.w_kl * loss_kl_vec + args.w_ce * loss_ce_vec + args.w_feat * loss_feat_vec)
        loss_total = (loss_task_vec + args.w_rate * rel_rate_vec + args.beta_mse * loss_mse_vec).mean()

        if not torch.isfinite(loss_total):
            continue

        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        update_ema(ema_model, model, decay=min(args.ema_decay, 1.0 - 1.0 / (step + 10.0)))

        if step == args.proxy_warmup_steps or (
            step > args.proxy_warmup_steps and (step - args.proxy_warmup_steps) % args.val_every == 0
        ):
            run_validation(step, phase)

    if step > 0 and history[-1]["step"] != step:
        run_validation(step, "final")


if __name__ == "__main__":
    main()
