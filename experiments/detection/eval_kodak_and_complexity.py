#!/usr/bin/env python3
"""
Kodak (24 lossless PNG images) HVS Perceptual Quality (PSNR, MS-SSIM, LPIPS-Alex, LPIPS-VGG)
and Exact Parameter / GMACs / A100 Inference Latency Profiling (224x224 & 640x384)
comparing BPG Anchor, T-SCOPE v3 Zero-Shot, and T-SCOPE-Det (FT) vs Lu et al. (IEEE TCSVT 2024).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import lpips
import numpy as np
import torch
from pytorch_msssim import ms_ssim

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


QPS_BPG = [44, 41, 37, 34, 31, 28]


@torch.no_grad()
def evaluate_kodak_variant(
    kodak_rgbs: List[np.ndarray],
    device: torch.device,
    lpips_alex: torch.nn.Module,
    lpips_vgg: torch.nn.Module,
    tscope_model: Optional[torch.nn.Module] = None,
    qps: List[int] = QPS_BPG,
    bpg_m_level: int = 8,
) -> Dict[str, Any]:
    tot_pix = sum(im.shape[0] * im.shape[1] for im in kodak_rgbs)
    per_qp: Dict[str, Any] = {}

    for qp in qps:
        if tscope_model is not None:
            sev = bpg_qp_to_severity(qp)
            pre_rgbs = tscope_preprocess_rgb_batch(
                tscope_model, kodak_rgbs, severity=sev, device=device, family_id=0, use_bf16=False
            )
        else:
            pre_rgbs = kodak_rgbs

        dec_rgbs, szs = bpg_encode_decode_batch_parallel(pre_rgbs, [qp] * len(pre_rgbs), m_level=bpg_m_level)
        bpp = (sum(szs) * 8.0) / float(tot_pix)

        psnr_list, msssim_list, lp_alex_list, lp_vgg_list = [], [], [], []
        for orig, dec in zip(kodak_rgbs, dec_rgbs):
            mse = float(np.mean((orig.astype(np.float64) - dec.astype(np.float64)) ** 2))
            psnr = 100.0 if mse < 1e-12 else 10.0 * np.log10((255.0 ** 2) / mse)
            psnr_list.append(psnr)

            t_o = torch.from_numpy(orig).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
            t_d = torch.from_numpy(dec).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0

            ms_val = float(ms_ssim(t_o, t_d, data_range=1.0, size_average=True).item())
            msssim_list.append(ms_val)

            la = float(lpips_alex(t_o * 2.0 - 1.0, t_d * 2.0 - 1.0).item())
            lv = float(lpips_vgg(t_o * 2.0 - 1.0, t_d * 2.0 - 1.0).item())
            lp_alex_list.append(la)
            lp_vgg_list.append(lv)

        per_qp[str(qp)] = {
            "bpp": round(float(bpp), 5),
            "psnr_db": round(float(np.mean(psnr_list)), 4),
            "ms_ssim": round(float(np.mean(msssim_list)), 5),
            "lpips_alex": round(float(np.mean(lp_alex_list)), 5),
            "lpips_vgg": round(float(np.mean(lp_vgg_list)), 5),
            "one_minus_lpips_alex": round(float(1.0 - np.mean(lp_alex_list)), 5),
            "one_minus_lpips_vgg": round(float(1.0 - np.mean(lp_vgg_list)), 5),
        }
        r = per_qp[str(qp)]
        print(
            f"  QP={qp} | bpp={r['bpp']:.4f} | PSNR={r['psnr_db']:.2f} dB | "
            f"MS-SSIM={r['ms_ssim']:.4f} | LPIPS(Alex)={r['lpips_alex']:.4f} | LPIPS(VGG)={r['lpips_vgg']:.4f}",
            flush=True,
        )
    return per_qp


@torch.no_grad()
def profile_complexity_and_latency(
    model: torch.nn.Module,
    device: torch.device,
    resolutions: List[tuple] = [(224, 224), (384, 640)],
    warmup: int = 50,
    iters: int = 200,
) -> Dict[str, Any]:
    model.eval()
    total_params = int(sum(p.numel() for p in model.parameters()))
    trainable_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    profiles: Dict[str, Any] = {
        "total_params": total_params,
        "params_millions": round(total_params / 1e6, 4),
        "lu2024_npp_params_millions": 9.42,
        "param_reduction_vs_lu2024_pct": round((1.0 - (total_params / 1e6) / 9.42) * 100.0, 2),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "resolutions": {},
    }

    fam_t = torch.zeros((1,), device=device, dtype=torch.long)
    sev_t = torch.tensor([0.5], device=device, dtype=torch.float32)

    for (h, w) in resolutions:
        res_key = f"{w}x{h}" if w != h else f"{h}x{w}"
        gmac_spatial = model.estimate_gmacs(height=h, width=w, clip_len=1, disable_temporal=True)
        gmac_video = model.estimate_gmacs(height=h, width=w, clip_len=32, reuse_iframe_qp=True, keyframe_stride=32)

        x = torch.rand((1, 3, h, w), device=device, dtype=torch.float32)
        res_entry: Dict[str, Any] = {
            "height": h,
            "width": w,
            "single_image_gmacs": gmac_spatial["gmacs_per_frame"],
            "video_k32_gmacs_per_frame": gmac_video["gmacs_per_frame"],
            "latency_ms": {},
        }

        for prec_name, use_bf16 in [("fp32", False), ("bf16", True)]:
            if use_bf16 and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
                continue
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            for _ in range(warmup):
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    _ = model(x, fam_t, sev_t, reuse_iframe_qp=False, disable_temporal=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            times_ms: List[float] = []
            for _ in range(iters):
                if device.type == "cuda":
                    ev_s = torch.cuda.Event(enable_timing=True)
                    ev_e = torch.cuda.Event(enable_timing=True)
                    ev_s.record()
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        _ = model(x, fam_t, sev_t, reuse_iframe_qp=False, disable_temporal=True)
                    ev_e.record()
                    torch.cuda.synchronize(device)
                    times_ms.append(float(ev_s.elapsed_time(ev_e)))
                else:
                    t0 = time.perf_counter()
                    _ = model(x, fam_t, sev_t, reuse_iframe_qp=False, disable_temporal=True)
                    times_ms.append((time.perf_counter() - t0) * 1000.0)

            peak_mb = (
                round(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2), 2)
                if device.type == "cuda"
                else 0.0
            )
            arr = np.asarray(times_ms, dtype=np.float64)
            res_entry["latency_ms"][prec_name] = {
                "mean_ms": round(float(arr.mean()), 3),
                "std_ms": round(float(arr.std()), 3),
                "p50_ms": round(float(np.median(arr)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "fps": round(1000.0 / float(arr.mean()), 2),
                "peak_vram_mb": peak_mb,
            }
            print(
                f"[PROF] {res_key} ({prec_name}): mean={arr.mean():.3f} ms (p50={np.median(arr):.3f} ms, "
                f"{1000.0/arr.mean():.1f} FPS), GMACs={gmac_spatial['gmacs_per_frame']:.2f}, peak={peak_mb:.1f} MB",
                flush=True,
            )

        profiles["resolutions"][res_key] = res_entry
    return profiles


def main() -> None:
    parser = argparse.ArgumentParser(description="Kodak 24 HVS Perceptual & Complexity Evaluation")
    parser.add_argument("--kodak_root", type=str, default="/content/kodak")
    parser.add_argument("--zs_ckpt", type=str, default="/content/tscope_det/tscope_soup_full_tscope.pt")
    parser.add_argument("--ft_ckpt", type=str, default="/content/ckpts/tscope_det_bpg_ft.pt")
    parser.add_argument("--bpg_m_level", type=int, default=8)
    parser.add_argument("--output_json", type=str, default="/content/results/kodak_hvs_and_complexity.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kodak_paths = sorted(Path(args.kodak_root).glob("kodim*.png"))
    if len(kodak_paths) != 24:
        raise RuntimeError(f"Expected 24 Kodak images in {args.kodak_root}, found {len(kodak_paths)}")
    kodak_rgbs = [cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for p in kodak_paths]

    lpips_alex = lpips.LPIPS(net="alex").to(device).eval()
    lpips_vgg = lpips.LPIPS(net="vgg").to(device).eval()

    model_zs, _ = load_tscope_model(Path(args.zs_ckpt), device=device)
    model_ft, _ = load_tscope_model(Path(args.ft_ckpt), device=device)

    print("\n=== Kodak (24 imgs) BPG Anchor ===", flush=True)
    anc_qp = evaluate_kodak_variant(kodak_rgbs, device, lpips_alex, lpips_vgg, tscope_model=None, bpg_m_level=args.bpg_m_level)

    print("\n=== Kodak (24 imgs) T-SCOPE v3 Zero-Shot ===", flush=True)
    zs_qp = evaluate_kodak_variant(kodak_rgbs, device, lpips_alex, lpips_vgg, tscope_model=model_zs, bpg_m_level=args.bpg_m_level)

    print("\n=== Kodak (24 imgs) T-SCOPE-Det (FT) ===", flush=True)
    ft_qp = evaluate_kodak_variant(kodak_rgbs, device, lpips_alex, lpips_vgg, tscope_model=model_ft, bpg_m_level=args.bpg_m_level)

    def _compute_hvs_bdbr(test_qp: Dict[str, Any]) -> Dict[str, Any]:
        ar = [anc_qp[str(q)]["bpp"] for q in QPS_BPG]
        tr = [test_qp[str(q)]["bpp"] for q in QPS_BPG]
        out = {}
        for metric_key in ["psnr_db", "ms_ssim", "one_minus_lpips_alex", "one_minus_lpips_vgg"]:
            am = [anc_qp[str(q)][metric_key] for q in QPS_BPG]
            tm = [test_qp[str(q)][metric_key] for q in QPS_BPG]
            out[metric_key] = compute_bd_metrics(ar, am, tr, tm)
        return out

    bdbr_zs = _compute_hvs_bdbr(zs_qp)
    bdbr_ft = _compute_hvs_bdbr(ft_qp)

    print("\n=== Kodak HVS BDBR vs BPG (Lu et al. 2024: LPIPS +8.5%, MS-SSIM +8.8%) ===", flush=True)
    for tag, bd in [("T-SCOPE Zero-Shot", bdbr_zs), ("T-SCOPE-Det (FT)", bdbr_ft)]:
        print(
            f"  {tag:<18} | PSNR PCHIP={bd['psnr_db']['bdbr_pchip_pct']}% | "
            f"MS-SSIM PCHIP={bd['ms_ssim']['bdbr_pchip_pct']}% (Poly3={bd['ms_ssim']['bdbr_poly3_pct']}%) | "
            f"LPIPS-Alex PCHIP={bd['one_minus_lpips_alex']['bdbr_pchip_pct']}% (Poly3={bd['one_minus_lpips_alex']['bdbr_poly3_pct']}%) | "
            f"LPIPS-VGG PCHIP={bd['one_minus_lpips_vgg']['bdbr_pchip_pct']}%",
            flush=True,
        )

    print("\n=== Complexity & A100 Inference Latency Profiling ===", flush=True)
    prof = profile_complexity_and_latency(model_ft, device=device, resolutions=[(224, 224), (384, 640)])

    out_doc = {
        "dataset": "Kodak (24 lossless PNG images)",
        "codec": "libbpg (x265, m=8, 4:2:0)",
        "qps": QPS_BPG,
        "lu2024_reference_hvs_bdbr_vs_bpg": {
            "lpips_pct": 8.5,
            "ms_ssim_pct": 8.8,
            "fsim_pct": 7.3,
        },
        "variants": {
            "bpg_anchor": anc_qp,
            "tscope_zeroshot": zs_qp,
            "tscope_det_ft": ft_qp,
        },
        "bdbr_vs_bpg_anchor": {
            "tscope_zeroshot": bdbr_zs,
            "tscope_det_ft": bdbr_ft,
        },
        "complexity_and_latency": prof,
    }
    out_p = Path(args.output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_doc, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Kodak HVS & complexity profile -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
