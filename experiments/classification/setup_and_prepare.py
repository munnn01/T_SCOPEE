"""
Build/install Bellard libbpg (bpgenc/bpgdec) and Fraunhofer HHI VVC (vvencapp/vvdecapp),
acquire real 1,000-class ImageNet ILSVRC2012 val/train, and run 200-image calibration.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

WORK_DIR = Path("/content/tscope_cls")
DATA_DIR = Path("/content/imagenet_data")
BUILD_DIR = Path("/content/codec_builds")
sys.path.insert(0, str(WORK_DIR))


def run_cmd(cmd: str | List[str], cwd: Optional[str] = None, check: bool = True) -> subprocess.CompletedProcess:
    print(f"[CMD] {cmd}", flush=True)
    res = subprocess.run(
        cmd,
        shell=isinstance(cmd, str),
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if res.returncode != 0:
        print(res.stdout[-3000:], flush=True)
        if check:
            raise RuntimeError(f"Command failed (rc={res.returncode}): {cmd}")
    return res


def install_system_and_python_deps() -> None:
    run_cmd(
        "apt-get update -qq && apt-get install -y -qq "
        "build-essential cmake ninja-build nasm yasm pkg-config "
        "libpng-dev libjpeg-dev libx265-dev libnuma-dev git wget unzip"
    )
    run_cmd(f"{sys.executable} -m pip install -q --upgrade timm datasets huggingface_hub opencv-python-headless scipy tqdm")


def build_libbpg() -> Dict[str, Any]:
    if shutil.which("bpgenc") and shutil.which("bpgdec"):
        return {"status": "existing", "bpgenc": shutil.which("bpgenc"), "bpgdec": shutil.which("bpgdec")}
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    bpg_src = BUILD_DIR / "libbpg"
    if bpg_src.exists():
        shutil.rmtree(bpg_src)
    tar_path = BUILD_DIR / "libbpg-0.9.8.tar.gz"
    urllib.request.urlretrieve("https://bellard.org/bpg/libbpg-0.9.8.tar.gz", str(tar_path))
    with tarfile.open(str(tar_path), "r:gz") as tf:
        tf.extractall(str(BUILD_DIR))
    extracted = [p for p in BUILD_DIR.iterdir() if p.is_dir() and "libbpg" in p.name]
    extracted[0].rename(bpg_src)
    nproc = os.cpu_count() or 4
    run_cmd(f"make -j{nproc} USE_BPGVIEW= bpgdec", cwd=str(bpg_src), check=True)
    run_cmd(
        "gcc -O2 -Wall -D_FILE_OFFSET_BITS=64 -D_LARGEFILE_SOURCE -D_REENTRANT "
        "-I. -DUSE_X265 -DCONFIG_BPG_VERSION='\"0.9.8\"' -c bpgenc.c -o bpgenc.o && "
        "gcc -O2 -Wall -I. -DUSE_X265 -c x265_glue.c -o x265_glue.o && "
        "g++ -o bpgenc bpgenc.o x265_glue.o -lx265 -lpng -ljpeg -lpthread -lm -ldl -lnuma",
        cwd=str(bpg_src),
        check=True,
    )
    shutil.copy2(str(bpg_src / "bpgenc"), "/usr/local/bin/bpgenc")
    shutil.copy2(str(bpg_src / "bpgdec"), "/usr/local/bin/bpgdec")
    os.chmod("/usr/local/bin/bpgenc", 0o755)
    os.chmod("/usr/local/bin/bpgdec", 0o755)
    return {"status": "built", "bpgenc": shutil.which("bpgenc"), "bpgdec": shutil.which("bpgdec")}


def build_vvenc_vvdec() -> Dict[str, Any]:
    if shutil.which("vvencapp") and shutil.which("vvdecapp"):
        return {"status": "existing", "vvencapp": shutil.which("vvencapp"), "vvdecapp": shutil.which("vvdecapp")}
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    nproc = os.cpu_count() or 4
    if not shutil.which("vvencapp"):
        d = BUILD_DIR / "vvenc"
        run_cmd(f"git clone --depth 1 --branch v1.12.1 https://github.com/fraunhoferhhi/vvenc.git {d}")
        run_cmd(
            f"cmake -S {d} -B {d}/build -G Ninja -DCMAKE_BUILD_TYPE=Release "
            f"-DVVENC_ENABLE_LINK_TIME_OPT=OFF -DVVENC_INSTALL_FULLFEATURE_APP=OFF && "
            f"cmake --build {d}/build --target vvencapp -j{nproc}"
        )
        b = next(p for p in list((d / "bin").rglob("vvencapp")) + list((d / "build").rglob("vvencapp")) if p.is_file() and os.access(p, os.X_OK))
        shutil.copy2(str(b), "/usr/local/bin/vvencapp")
        os.chmod("/usr/local/bin/vvencapp", 0o755)
    if not shutil.which("vvdecapp"):
        d = BUILD_DIR / "vvdec"
        run_cmd(f"git clone --depth 1 --branch v2.3.0 https://github.com/fraunhoferhhi/vvdec.git {d}")
        run_cmd(
            f"cmake -S {d} -B {d}/build -G Ninja -DCMAKE_BUILD_TYPE=Release "
            f"-DVVDEC_ENABLE_LINK_TIME_OPT=OFF && cmake --build {d}/build --target vvdecapp -j{nproc}"
        )
        b = next(p for p in list((d / "bin").rglob("vvdecapp")) + list((d / "build").rglob("vvdecapp")) if p.is_file() and os.access(p, os.X_OK))
        shutil.copy2(str(b), "/usr/local/bin/vvdecapp")
        os.chmod("/usr/local/bin/vvdecapp", 0o755)
    return {"status": "built", "vvencapp": shutil.which("vvencapp"), "vvdecapp": shutil.which("vvdecapp")}


if __name__ == "__main__":
    install_system_and_python_deps()
    print("BPG:", build_libbpg())
    print("VVC:", build_vvenc_vvdec())
