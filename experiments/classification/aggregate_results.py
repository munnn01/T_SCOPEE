"""
Aggregate raw per-variant BPG & VVC ImageNet classification JSONs into final
structured benchmark JSON bundles with exact PCHIP & poly3 BD-Rate (%) and
BD-Top1 (%) vs Anchor, side-by-side with Lu et al. (IEEE TCSVT 2024).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from codec_utils import (
    bjontegaard_delta_metric_pchip,
    bjontegaard_delta_rate_pchip,
    bjontegaard_delta_rate_poly3,
)

LU_2024_REF = {
    "bpg": {
        "resnet50": {
            "paper_table_iii_bdbr_pct": -22.5,
            "vector_fig5b_poly3_bdbr_pct": -22.54,
            "vector_fig5b_pchip_bdbr_pct": -22.79,
            "vector_fig5b_bd_top1_pchip": 3.293,
        },
        "swin_t": {
            "paper_table_iii_bdbr_pct": -19.6,
            "vector_fig5b_poly3_bdbr_pct": -16.66,
            "vector_fig5b_pchip_bdbr_pct": -13.05,
            "vector_fig5b_bd_top1_pchip": 1.5657,
        },
        "vit_b_16": {
            "paper_table_iii_bdbr_pct": -16.2,
            "vector_fig5b_poly3_bdbr_pct": -19.28,
            "vector_fig5b_pchip_bdbr_pct": -9.05,
            "vector_fig5b_bd_top1_pchip": 1.1613,
        },
    },
    "vvc": {
        "resnet50": {
            "paper_sec_iv_c3_bdbr_pct": -15.6,
            "paper_note": ">15.6% bitrate reduction (Fig. 7c)",
            "vector_fig7c_poly3_bdbr_pct": -14.61,
            "vector_fig7c_pchip_bdbr_pct": -14.59,
            "vector_fig7c_bd_top1_pchip": 4.4564,
        },
        "resnest50d": {
            "paper_sec_iv_c3_bdbr_pct": -12.9,
            "paper_note": ">12.9% bitrate reduction (Fig. 7c)",
            "vector_fig7c_poly3_bdbr_pct": -11.97,
            "vector_fig7c_pchip_bdbr_pct": -11.81,
            "vector_fig7c_bd_top1_pchip": 3.0804,
        },
    },
}


def extract_curve(raw: Dict[str, Any], backbone: str, metric_key: str = "top1_acc") -> Dict[str, Any]:
    qps = sorted(int(q) for q in raw["per_qp"].keys())
    points = []
    for q in qps:
        entry = raw["per_qp"][str(q)]
        bb = entry["backbones"][backbone]
        points.append(
            {
                "qp": q,
                "bpp": float(entry["bpp"]),
                "top1_acc": float(bb["top1_acc"]),
                "top5_acc": float(bb["top5_acc"]),
                "psnr_vs_orig_db": float(entry["psnr_vs_orig_db"]),
                "mean_eff_attn": entry.get("preprocess_stats", {}).get("mean_eff_attn"),
            }
        )
    return {
        "qps": qps,
        "rates_bpp": [p["bpp"] for p in points],
        "metrics": [p[metric_key] for p in points],
        "points": points,
    }


def safe_bd(fn, ra, ma, rt, mt):
    try:
        v = float(fn(ra, ma, rt, mt))
        return round(v, 4) if math.isfinite(v) else None
    except Exception:
        return None


def summarize_codec(results_dir: Path, codec: str, backbones: List[str]) -> Dict[str, Any]:
    variants = ["anchor", "tscope_zeroshot", "tscope_cls_ft"]
    raw_by_var = {}
    for v in variants:
        fp = results_dir / f"imagenet_{codec}_{v}.json"
        if fp.is_file():
            raw_by_var[v] = json.loads(fp.read_text(encoding="utf-8"))

    if "anchor" not in raw_by_var:
        return {"status": "missing_anchor"}

    anchor_raw = raw_by_var["anchor"]
    out: Dict[str, Any] = {
        "codec": codec,
        "codec_config": anchor_raw.get("codec_config"),
        "dataset": anchor_raw.get("dataset"),
        "hardware": anchor_raw.get("hardware"),
        "clean_uncompressed": anchor_raw.get("clean_uncompressed"),
        "backbones": {},
    }

    for bb in backbones:
        anc_t1 = extract_curve(anchor_raw, bb, "top1_acc")
        anc_t5 = extract_curve(anchor_raw, bb, "top5_acc")
        bb_entry: Dict[str, Any] = {
            "clean_top1_acc": anchor_raw.get("clean_uncompressed", {}).get(bb, {}).get("top1_acc"),
            "clean_top5_acc": anchor_raw.get("clean_uncompressed", {}).get(bb, {}).get("top5_acc"),
            "lu2024_reference": LU_2024_REF.get(codec, {}).get(bb),
            "variants": {
                "anchor": {
                    "points": anc_t1["points"],
                    "bdbr_top1_pchip_pct": 0.0,
                    "bdbr_top1_poly3_pct": 0.0,
                    "bd_top1_pchip_pct": 0.0,
                }
            },
        }
        for v in ("tscope_zeroshot", "tscope_cls_ft"):
            if v not in raw_by_var:
                continue
            tst_t1 = extract_curve(raw_by_var[v], bb, "top1_acc")
            tst_t5 = extract_curve(raw_by_var[v], bb, "top5_acc")
            bb_entry["variants"][v] = {
                "points": tst_t1["points"],
                "bdbr_top1_pchip_pct": safe_bd(
                    bjontegaard_delta_rate_pchip, anc_t1["rates_bpp"], anc_t1["metrics"], tst_t1["rates_bpp"], tst_t1["metrics"]
                ),
                "bdbr_top1_poly3_pct": safe_bd(
                    bjontegaard_delta_rate_poly3, anc_t1["rates_bpp"], anc_t1["metrics"], tst_t1["rates_bpp"], tst_t1["metrics"]
                ),
                "bd_top1_pchip_pct": safe_bd(
                    bjontegaard_delta_metric_pchip, anc_t1["rates_bpp"], anc_t1["metrics"], tst_t1["rates_bpp"], tst_t1["metrics"]
                ),
                "bdbr_top5_pchip_pct": safe_bd(
                    bjontegaard_delta_rate_pchip, anc_t5["rates_bpp"], anc_t5["metrics"], tst_t5["rates_bpp"], tst_t5["metrics"]
                ),
                "bdbr_top5_poly3_pct": safe_bd(
                    bjontegaard_delta_rate_poly3, anc_t5["rates_bpp"], anc_t5["metrics"], tst_t5["rates_bpp"], tst_t5["metrics"]
                ),
            }
        out["backbones"][bb] = bb_entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--train_log", default="")
    parser.add_argument("--out_summary", required=True)
    args = parser.parse_args()

    rdir = Path(args.results_dir)
    summary = {
        "schema_version": 1,
        "bpg": summarize_codec(rdir, "bpg", ["resnet50", "swin_t", "vit_b_16"]),
        "vvc": summarize_codec(rdir, "vvc", ["resnet50", "resnest50d"]),
    }
    if args.train_log and Path(args.train_log).is_file():
        summary["training_summary"] = json.loads(Path(args.train_log).read_text(encoding="utf-8"))

    out_p = Path(args.out_summary)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote classification benchmark summary -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
