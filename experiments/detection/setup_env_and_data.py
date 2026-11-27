#!/usr/bin/env python3
"""
Step 1: Provision Colab A100 VM environment for COCO Detection + BPG + JPEG + Kodak HVS:
  - Build real Bellard libbpg (`bpgenc`, `bpgdec` with x265 backend) from source
  - Install/verify pycocotools, lpips, pytorch-msssim, Pillow/libjpeg-turbo
  - Download COCO 2017 val (5,000 imgs), COCO 2017 train (118,287 imgs), annotations, Kodak (24 PNGs)
  - Calibrate BPG & JPEG bpp/PSNR on Kodak + 100 COCO val images and benchmark parallel throughput
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch


ROOT = Path("/content/tscope_det")
COCO_ROOT = Path("/content/coco2017")
KODAK_ROOT = Path("/content/kodak")
RES_DIR = Path("/content/results")
RES_DIR.mkdir(parents=True, exist_ok=True)


def run_cmd(cmd: List[str], cwd: str | None = None, check: bool = True) -> subprocess.CompletedProcess:
    print(f"[CMD] {' '.join(cmd)}", flush=True)
    return subprocess.run(cmd, cwd=cwd, check=check)


def install_python_deps() -> None:
    pkgs = ["pycocotools", "lpips", "pytorch-msssim"]
    missing = []
    for mod, pkg in [("pycocotools", "pycocotools"), ("lpips", "lpips"), ("pytorch_msssim", "pytorch-msssim")]:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        run_cmd([sys.executable, "-m", "pip", "install", "-q"] + missing)
    print("[ENV] Python packages verified: pycocotools, lpips, pytorch-msssim", flush=True)


def build_libbpg() -> Dict[str, str]:
    if shutil.which("bpgenc") and shutil.which("bpgdec"):
        print("[BPG] Already installed in PATH.", flush=True)
        return {"bpgenc": shutil.which("bpgenc") or "", "bpgdec": shutil.which("bpgdec") or ""}

    t0 = time.perf_counter()
    run_cmd(["apt-get", "update", "-qq"])
    run_cmd([
        "apt-get", "install", "-y", "-qq",
        "build-essential", "cmake", "yasm", "nasm",
        "libpng-dev", "libjpeg-dev", "libx265-dev", "curl", "unzip",
    ])

    build_dir = Path("/tmp/libbpg_build")
    if build_dir.exists():
        shutil.rmtree(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)

    src_dir = None
    tar_path = build_dir / "libbpg-0.9.8.tar.gz"
    mirrors = [
        "https://bellard.org/bpg/libbpg-0.9.8.tar.gz",
        "https://github.com/mirrorer/libbpg/archive/refs/heads/master.tar.gz",
    ]
    for url in mirrors:
        try:
            run_cmd(["curl", "-fsSL", "--retry", "3", "-o", str(tar_path), url])
            run_cmd(["tar", "-xzf", str(tar_path), "-C", str(build_dir)])
            cands = [p for p in build_dir.iterdir() if p.is_dir() and "libbpg" in p.name.lower()]
            if cands:
                src_dir = cands[0]
                break
        except Exception as exc:
            print(f"[BPG] Mirror failed ({url}): {exc}", flush=True)

    if src_dir is None:
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/mirrorer/libbpg.git", str(build_dir / "libbpg")])
        src_dir = build_dir / "libbpg"

    mk_path = src_dir / "Makefile"
    mk_txt = mk_path.read_text(encoding="utf-8", errors="replace")
    lines = []
    for line in mk_txt.splitlines():
        if line.startswith("USE_BPGVIEW="):
            lines.append("USE_BPGVIEW=n")
        elif line.startswith("USE_EMCC="):
            lines.append("USE_EMCC=n")
        elif line.startswith("USE_JCTVC="):
            lines.append("USE_JCTVC=n")
        elif line.startswith("USE_X265="):
            lines.append("USE_X265=y")
        else:
            lines.append(line)
    mk_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    ncpu = str(max(2, os.cpu_count() or 4))
    try:
        run_cmd(["make", f"-j{ncpu}", "bpgenc", "bpgdec"], cwd=str(src_dir))
    except subprocess.CalledProcessError:
        print("[BPG] Parallel make failed; trying USE_X265=y USE_JCTVC=n with -j2...", flush=True)
        run_cmd(["make", "clean"], cwd=str(src_dir), check=False)
        run_cmd(["make", "-j2", "USE_X265=y", "USE_JCTVC=n", "USE_BPGVIEW=n", "USE_EMCC=n", "bpgenc", "bpgdec"], cwd=str(src_dir))

    shutil.copy2(src_dir / "bpgenc", "/usr/local/bin/bpgenc")
    shutil.copy2(src_dir / "bpgdec", "/usr/local/bin/bpgdec")
    os.chmod("/usr/local/bin/bpgenc", 0o755)
    os.chmod("/usr/local/bin/bpgdec", 0o755)

    print(f"[BPG] Built & installed bpgenc + bpgdec in {time.perf_counter() - t0:.1f}s", flush=True)
    return {"bpgenc": "/usr/local/bin/bpgenc", "bpgdec": "/usr/local/bin/bpgdec"}


def download_coco(include_train: bool = True) -> None:
    COCO_ROOT.mkdir(parents=True, exist_ok=True)
    items = [
        ("val2017", "http://images.cocodataset.org/zips/val2017.zip", COCO_ROOT / "val2017", 5000),
        ("annotations", "http://images.cocodataset.org/annotations/annotations_trainval2017.zip", COCO_ROOT / "annotations", 1),
    ]
    if include_train:
        items.append(("train2017", "http://images.cocodataset.org/zips/train2017.zip", COCO_ROOT / "train2017", 118000))

    for name, url, target_dir, min_files in items:
        if target_dir.is_dir():
            ext = "*.json" if name == "annotations" else "*.jpg"
            cnt = sum(1 for _ in target_dir.glob(ext))
            if cnt >= min_files:
                print(f"[COCO] {name} already ready ({cnt} files).", flush=True)
                continue
        t0 = time.perf_counter()
        zpath = COCO_ROOT / f"{name}.zip"
        print(f"[COCO] Downloading {url} ...", flush=True)
        run_cmd(["curl", "-fSL", "--retry", "5", "-C", "-", "-o", str(zpath), url])
        print(f"[COCO] Extracting {zpath.name} ...", flush=True)
        run_cmd(["unzip", "-q", "-o", str(zpath), "-d", str(COCO_ROOT)])
        zpath.unlink(missing_ok=True)
        print(f"[COCO] {name} ready in {time.perf_counter() - t0:.1f}s", flush=True)


def download_kodak() -> List[Path]:
    KODAK_ROOT.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    mirror_templates = [
        "https://r0k.us/graphics/kodak/kodak/kodim{idx:02d}.png",
        "http://r0k.us/graphics/kodak/kodak/kodim{idx:02d}.png",
        "https://raw.githubusercontent.com/codenjoy/kodak/main/kodim{idx:02d}.png",
        "https://huggingface.co/datasets/eugenesiow/Kodak/resolve/main/kodim{idx:02d}.png",
        "https://raw.githubusercontent.com/dcoalson/kodak/master/kodim{idx:02d}.png",
    ]
    for idx in range(1, 25):
        out_p = KODAK_ROOT / f"kodim{idx:02d}.png"
        if out_p.exists() and out_p.stat().st_size > 10000:
            im = cv2.imread(str(out_p), cv2.IMREAD_COLOR)
            if im is not None and sorted(im.shape[:2]) == [512, 768]:
                paths.append(out_p)
                continue
        ok = False
        for tmpl in mirror_templates:
            url = tmpl.format(idx=idx)
            try:
                subprocess.run(
                    ["curl", "-fsSL", "--max-time", "20", "--retry", "2", "-o", str(out_p), url],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                im = cv2.imread(str(out_p), cv2.IMREAD_COLOR)
                if im is not None and sorted(im.shape[:2]) == [512, 768]:
                    ok = True
                    break
            except Exception:
                continue
        if not ok:
            raise RuntimeError(f"Failed to download Kodak image kodim{idx:02d}.png from all mirrors.")
        paths.append(out_p)
    print(f"[KODAK] Verified all {len(paths)} lossless PNG images (512x768 / 768x512).", flush=True)
    return paths


def run_calibration(kodak_paths: List[Path]) -> Dict:
    sys.path.insert(0, str(ROOT))
    from codecs_and_metrics import (
        bpg_encode_decode_batch_parallel,
        detect_bpgdec_ppm_support,
        jpeg_encode_decode_batch_parallel,
    )

    ppm_ok = detect_bpgdec_ppm_support()
    print(f"[CALIB] bpgdec PPM support = {ppm_ok}", flush=True)

    kodak_imgs = [cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for p in kodak_paths]
    kodak_pix = sum(im.shape[0] * im.shape[1] for im in kodak_imgs)

    def _psnr(a: np.ndarray, b: np.ndarray) -> float:
        mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
        return 100.0 if mse < 1e-12 else 10.0 * np.log10((255.0 ** 2) / mse)

    kodak_bpg = {}
    for qp in [44, 41, 37, 34, 31, 28]:
        decs, szs = bpg_encode_decode_batch_parallel(kodak_imgs, [qp] * len(kodak_imgs), m_level=8)
        bpp = (sum(szs) * 8.0) / float(kodak_pix)
        psnr = float(np.mean([_psnr(o, d) for o, d in zip(kodak_imgs, decs)]))
        kodak_bpg[str(qp)] = {"bpp": round(bpp, 5), "psnr_db": round(psnr, 3)}
        print(f"[CALIB] Kodak BPG QP={qp}: bpp={bpp:.4f}, PSNR={psnr:.2f} dB", flush=True)

    kodak_jpeg = {}
    bpg_qps = np.array([44, 41, 37, 34, 31, 28], dtype=np.float64)
    bpg_psnrs = np.array([kodak_bpg[str(q)]["psnr_db"] for q in [44, 41, 37, 34, 31, 28]], dtype=np.float64)
    jpeg_sev_map = {}
    for q in [10, 20, 30, 40, 50, 65]:
        decs, szs = jpeg_encode_decode_batch_parallel(kodak_imgs, [q] * len(kodak_imgs))
        bpp = (sum(szs) * 8.0) / float(kodak_pix)
        psnr = float(np.mean([_psnr(o, d) for o, d in zip(kodak_imgs, decs)]))
        matched_qp = float(np.interp(psnr, bpg_psnrs, bpg_qps))
        matched_sev = float(np.clip((matched_qp - 22.0) / 25.0, 0.05, 0.95))
        jpeg_sev_map[str(q)] = round(matched_sev, 4)
        kodak_jpeg[str(q)] = {
            "bpp": round(bpp, 5),
            "psnr_db": round(psnr, 3),
            "psnr_matched_bpg_qp": round(matched_qp, 2),
            "psnr_matched_severity": round(matched_sev, 4),
        }
        print(
            f"[CALIB] Kodak JPEG Q={q}: bpp={bpp:.4f}, PSNR={psnr:.2f} dB "
            f"-> matched BPG QP={matched_qp:.1f} (sev={matched_sev:.3f})",
            flush=True,
        )

    val_imgs_p = sorted((COCO_ROOT / "val2017").glob("*.jpg"))[:100]
    coco100 = [cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB) for p in val_imgs_p]
    coco_pix = sum(im.shape[0] * im.shape[1] for im in coco100)
    coco_bpg = {}
    for m_lvl in [8, 6, 5, 4]:
        t0 = time.perf_counter()
        _, szs37 = bpg_encode_decode_batch_parallel(coco100, [37] * len(coco100), m_level=m_lvl)
        dt = time.perf_counter() - t0
        bpp37 = (sum(szs37) * 8.0) / float(coco_pix)
        coco_bpg[f"qp37_m{m_lvl}"] = {
            "bpp": round(bpp37, 5),
            "sec_per_100": round(dt, 2),
            "est_sec_5000": round(dt * 50.0, 1),
        }
        print(
            f"[CALIB] COCO-100 BPG QP=37 m={m_lvl}: bpp={bpp37:.4f} (Table V=0.1851), "
            f"{dt:.2f}s/100 imgs (~{dt*50:.0f}s/5k)",
            flush=True,
        )

    for qp in [44, 41, 34, 31, 28]:
        _, szs = bpg_encode_decode_batch_parallel(coco100, [qp] * len(coco100), m_level=8)
        bpp = (sum(szs) * 8.0) / float(coco_pix)
        coco_bpg[f"qp{qp}_m8"] = {"bpp": round(bpp, 5)}
        print(f"[CALIB] COCO-100 BPG QP={qp} m=8: bpp={bpp:.4f}", flush=True)

    coco_jpeg = {}
    for q in [10, 20, 30, 40, 50, 65]:
        t0 = time.perf_counter()
        _, szs = jpeg_encode_decode_batch_parallel(coco100, [q] * len(coco100))
        dt = time.perf_counter() - t0
        bpp = (sum(szs) * 8.0) / float(coco_pix)
        coco_jpeg[str(q)] = {"bpp": round(bpp, 5), "sec_per_100": round(dt, 2)}
        print(f"[CALIB] COCO-100 JPEG Q={q}: bpp={bpp:.4f} ({dt:.2f}s/100)", flush=True)

    st_vfs = os.statvfs("/content")
    free_gb = (st_vfs.f_bavail * st_vfs.f_frsize) / (1024 ** 3)
    print(f"[DISK] /content free space = {free_gb:.1f} GB", flush=True)

    calib = {
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "cuda_available": torch.cuda.is_available(),
        "cpu_count": os.cpu_count(),
        "content_free_gb": round(free_gb, 2),
        "bpgdec_ppm_support": ppm_ok,
        "kodak_bpg": kodak_bpg,
        "kodak_jpeg": kodak_jpeg,
        "jpeg_psnr_matched_severity_map": jpeg_sev_map,
        "coco100_bpg": coco_bpg,
        "coco100_jpeg": coco_jpeg,
    }
    out_p = RES_DIR / "env_calibration.json"
    out_p.write_text(json.dumps(calib, indent=2), encoding="utf-8")
    print(f"[CALIB] Saved calibration -> {out_p}", flush=True)
    return calib


def main() -> None:
    print(f"[ENV] PyTorch {torch.__version__}, CUDA={torch.cuda.is_available()}, "
          f"GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}, "
          f"CPUs={os.cpu_count()}", flush=True)
    install_python_deps()
    build_libbpg()
    download_coco(include_train=True)
    kodak_paths = download_kodak()
    run_calibration(kodak_paths)
    print("[SETUP] ALL ENVIRONMENT & DATA READY!", flush=True)


if __name__ == "__main__":
    main()
