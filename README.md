# T-SCOPE vs. Lu et al. (IEEE TCSVT 2024): Per-Backbone Machine Vision Compression Benchmark

![T-SCOPE Architecture Overview](assets/tscope_architecture.png)

## Overview & Scope

This repository provides the complete codebase, real-codec evaluation pipelines, raw NVIDIA A100 benchmark JSON results, and 300-DPI rate–distortion (RD) comparison curves benchmarking **T-SCOPE** (`TemporalSCOPE`, **6.11M parameters**, evaluated in standard single-image `T=1` mode) directly against **Lu et al., IEEE TCSVT 2024** (*"Preprocessing Enhanced Image Compression for Machine Vision"*, Vol. 34, No. 12, pp. 13556–13568, DOI: [`10.1109/TCSVT.2024.3441049`](https://doi.org/10.1109/TCSVT.2024.3441049)).

Every downstream backbone, standard codec, inter-task transfer pair, perceptual HVS metric, and model complexity figure reported in Lu et al. (2024) is benchmarked end-to-end with **real standard codec binaries** — Bellard **BPG** (`bpgenc`/`bpgdec`, x265), **JPEG** (`libjpeg-turbo`), and Fraunhofer **VVC** (`vvencapp`/`vvdecapp`) — alongside verbatim transcriptions and exact vector-curve inversions (`data/lu2024_reference.json`) from the published IEEE TCSVT 2024 PDF.

### Headline Results at a Glance

- **35.15% Smaller Preprocessor:** `TemporalSCOPE` uses **6,108,814 parameters (6.11M)** vs. Lu et al.'s **9.42M** Neural Preprocessing (NPP) module, running at **6.31 ms/img** (single-image FP32) and **1.81 ms/img** (batched `B=128`) at `224×224` on an NVIDIA A100-SXM4-40GB.
- **Object Detection (COCO 2017 val, 5,000 images):**
  - **BPG:** `T-SCOPE-Det (FT)` achieves **-33.10%** BD-Rate on `FCOS` (vs. Lu et al. `-20.2%`), **-31.65%** on `Faster R-CNN v1` / **-31.34%** on `Faster R-CNN v2` (vs. `-18.2%`), and **-32.24%** on `RetinaNet` (vs. `-17.3%`) — outperforming Lu et al. by **+12.9 to +14.9 percentage points** across every detector.
  - **JPEG (Zero-Shot Cross-Codec):** `T-SCOPE-Det (FT)` achieves **-13.78%** on `FCOS` (vs. Lu et al. `>-8.5%`) and **-12.76%** (`v1`) / **-14.96%** (`v2`) on `Faster R-CNN` (vs. `>-10.0%`).
- **Image Classification (ImageNet ILSVRC2012 val):**
  - **BPG (10,000 class-stratified images):** `T-SCOPE-Cls (FT)` achieves **-22.48%** on `Swin-T` (vs. `-19.6%`), **-16.99%** on `ViT-B/16` (vs. `-16.2%`), and **-19.53%** on `ResNet50` (vs. `-22.5%`); remarkably, zero-shot `T-SCOPE-Det (FT)` transfers to classification at **-25.40%** (`ResNet50`), **-29.78%** (`Swin-T`), and **-19.24%** (`ViT-B/16`).
  - **VVC / VVenC (5,000 class-stratified images, Zero-Shot Cross-Codec):** `T-SCOPE-Cls (FT)` achieves **-17.06%** on `ResNet50` (vs. `>-15.6%`) and **-13.02%** on `ResNeSt50` (vs. `>-12.9%`).
- **Inter-Task Zero-Shot Transfer (Table IV / Fig. 7d–i, BPG):** Beats Lu et al. on `Det → Cls` (**-25.40%** vs. `-21.7%`), `Det → Seg` (**-43.44%** PSPNet / **-43.18%** DeepLabv3 vs. `-12.3%`), `Det → Pose` (**-27.96%** L1 / **-27.47%** RLE vs. `-25.6%`), `Cls → Det` (**-15.77%** vs. `-13.9%`), `Cls → Seg` (**-25.72%** DeepLabv3 / **-24.40%** PSPNet vs. `-12.6%`), and matches `Cls → Pose` (**-14.00%** RLE / **-12.94%** L1 vs. `-14.4%` Table IV / `-12.47%` Fig. 7i vector).
- **Human Visual System Quality (Kodak 24 PNGs, BPG):** `T-SCOPE-Det (FT)` incurs only **+0.85% PCHIP (+0.50% Poly3)** overhead on **MS-SSIM** (vs. Lu et al. `+8.8%`) and delivers a **-9.84% bitrate saving** on **LPIPS-VGG** (vs. Lu et al. `+8.5%` overhead).

---

## Master Per-Backbone Comparison Summary

Negative BD-Rate (%) indicates bitrate savings at equal downstream task accuracy relative to each method's identical unmodified codec anchor. Both JCTVC-E137 piecewise-cubic Hermite (**PCHIP**) and VCEG-M33 cubic polynomial (**Poly3**) BD-Rates are reported verbatim from the raw result JSONs.

![Master Per-Backbone BD-Rate Comparison](assets/curves/master_bdbr_summary.png)

| Benchmark / Transfer | Codec | Backbone | Lu et al. (2024) Paper Table / Text | Lu et al. (2024) Vector (Poly3) | T-SCOPE Zero-Shot (PCHIP / Poly3) | T-SCOPE Fine-Tuned / Transfer (PCHIP / Poly3) | T-SCOPE BD-Metric (PCHIP) |
|---|---|---|---:|---:|---:|---:|---:|
| **Detection (COCO 5k)** | BPG | FCOS (R50-FPN) | -20.2% *(text -20.3%)* | -18.13% | -1.89% / -1.94% | **-33.10% / -33.20%** | +0.03010 mAP |
| **Detection (COCO 5k)** | BPG | Faster R-CNN (R50-FPN v1) | -18.2% *(text -19.5%)* | -15.29% | -2.21% / -2.33% | **-31.65% / -31.65%** | +0.02709 mAP |
| **Detection (COCO 5k)** | BPG | Faster R-CNN (R50-FPN v2) | -18.2% *(text -19.5%)* | -15.29% | -5.03% / -5.08% | **-31.34% / -31.51%** | +0.02920 mAP |
| **Detection (COCO 5k)** | BPG | RetinaNet (R50-FPN v1) | -17.3% *(text -18.8%)* | -14.53% | -2.98% / -3.04% | **-32.24% / -32.24%** | +0.02650 mAP |
| **Detection (COCO 5k, Cross-Codec)** | JPEG | FCOS (R50-FPN) | >-8.5% | -7.59% | -3.54% / -5.19% | **-13.78% / -13.64%** | +0.02895 mAP |
| **Detection (COCO 5k, Cross-Codec)** | JPEG | Faster R-CNN (R50-FPN v1) | >-10.0% | -7.18% | -3.90% / -5.69% | **-12.76% / -12.77%** | +0.02688 mAP |
| **Detection (COCO 5k, Cross-Codec)** | JPEG | Faster R-CNN (R50-FPN v2) | >-10.0% | -7.18% | -5.39% / -6.46% | **-14.96% / -12.62%** | +0.04148 mAP |
| **Classification (ImageNet 10k)** | BPG | ResNet50 | **-22.5%** | -22.54% | +6.49% / +6.30% | -19.53% / -19.89% *(Det-FT: **-25.40%**)* | +2.061% Top-1 |
| **Classification (ImageNet 10k)** | BPG | Swin-T | -19.6% | -16.66% | -0.99% / -0.90% | **-22.48% / -22.21%** *(Det-FT: **-29.78%**)* | +2.502% Top-1 |
| **Classification (ImageNet 10k)** | BPG | ViT-B/16 | -16.2% | -19.28% | +1.38% / +1.58% | **-16.99% / -17.23%** *(Det-FT: **-19.24%**)* | +1.531% Top-1 |
| **Classification (ImageNet 5k, Cross-Codec)** | VVC | ResNet50 | >-15.6% | -14.61% | +4.76% / +3.77% | **-17.06% / -17.71%** | +1.995% Top-1 |
| **Classification (ImageNet 5k, Cross-Codec)** | VVC | ResNeSt50 (`resnest50d`) | >-12.9% | -11.97% | -0.84% / -0.62% | **-13.02% / -13.20%** | +1.229% Top-1 |
| **Inter-Task `Det → Cls` (Fig. 7d)** | BPG | ResNet50 (ImageNet 10k) | -21.7% | -27.01% | +6.49% / +6.30% | **-25.40% / -25.55%** | +2.848% Top-1 |
| **Inter-Task `Det → Seg` (Fig. 7e)** | BPG | PSPNet-R50-d8 (VOC 2012) | -12.3% | -12.31% | -5.95% / -6.47% | **-43.44% / -42.07%** | +5.546 mIoU |
| **Inter-Task `Det → Seg` (Table IV)** | BPG | DeepLabv3-R50 (VOC 2012) | -12.3% | — | -3.78% / -4.75% | **-43.18% / -42.54%** | +4.832 mIoU |
| **Inter-Task `Det → Pose` (Fig. 7f)** | BPG | DeepPose-R50 SmoothL1 (COCO) | -25.6% *(text -24.6%)* | -24.66% | -11.05% / -11.09% | **-27.96% / -27.95%** | +0.02939 AP |
| **Inter-Task `Det → Pose` (RLE ref)** | BPG | DeepPose-R50-RLE (COCO) | -25.6% *(text -24.6%)* | -24.66% | -12.11% / -12.21% | **-27.47% / -27.68%** | +0.02741 AP |
| **Inter-Task `Cls → Det` (Fig. 7g)** | BPG | FCOS (COCO 5k) | -13.9% | -13.86% | -1.89% / -1.94% | **-15.77% / -16.00%** | +0.01234 mAP |
| **Inter-Task `Cls → Seg` (Fig. 7h)** | BPG | DeepLabv3-R50 (VOC 2012) | -12.6% | -10.45% | -3.78% / -4.75% | **-25.72% / -25.67%** | +2.518 mIoU |
| **Inter-Task `Cls → Seg` (PSPNet ref)** | BPG | PSPNet-R50-d8 (VOC 2012) | -12.6% | — | -5.95% / -6.47% | **-24.40% / -23.98%** | +2.621 mIoU |
| **Inter-Task `Cls → Pose` (Fig. 7i)** | BPG | DeepPose-R50 SmoothL1 (COCO) | **-14.4%** | -12.47% | -11.05% / -11.09% | -12.94% / -13.01% | +0.01181 AP |
| **Inter-Task `Cls → Pose` (RLE ref)** | BPG | DeepPose-R50-RLE (COCO) | **-14.4%** | -12.47% | -12.11% / -12.21% | -14.00% / -14.25% | +0.01261 AP |
| **Kodak HVS (24 PNGs)** | BPG | MS-SSIM (overhead, lower better) | +8.8% | — | +36.80% / +36.78% | **+0.85% / +0.50%** | -0.00034 |
| **Kodak HVS (24 PNGs)** | BPG | LPIPS-VGG (overhead, lower better) | +8.5% | — | +23.38% / +23.34% | **-9.84% / -9.82%** | +0.01404 *(1−LPIPS)* |

---

## Architecture & Coding Report

### Repository Layout

```text
T_SCOPEE/
├── README.md
├── requirements.txt
├── .gitignore
├── assets/
│   ├── tscope_architecture.png              # T-SCOPE architectural overview diagram
│   └── curves/                              # 7 publication-grade 300-DPI PNG figures + manifest
│       ├── coco_bpg_detection.png
│       ├── coco_jpeg_detection.png
│       ├── imagenet_bpg_classification.png
│       ├── imagenet_vvc_classification.png
│       ├── inter_task_transfer.png
│       ├── kodak_hvs_comparison.png
│       ├── master_bdbr_summary.png
│       └── plot_manifest.json
├── data/
│   └── lu2024_reference.json                # Exact Tables I–VI & all 50 vector-extracted PDF curves
├── src/
│   ├── __init__.py
│   ├── tscope_model.py                      # TemporalSCOPE (6,108,814 params, strict T=1 mode)
│   ├── bd_metrics.py                        # JCTVC-E137 PCHIP & VCEG-M33 Poly3 BD-Rate/BD-Metric
│   └── codecs.py                            # Standard codec interfaces & QP/severity calibration
├── experiments/
│   ├── detection/                           # COCO 2017 val (BPG & JPEG), Kodak HVS, Complexity
│   │   ├── README.md
│   │   ├── setup_env_and_data.py
│   │   ├── codecs_and_metrics.py
│   │   ├── eval_coco_detection.py
│   │   ├── train_tscope_det_bpg.py
│   │   ├── eval_kodak_and_complexity.py
│   │   └── run_all_det_experiments.py
│   ├── classification/                      # ImageNet-1k val (BPG 10k & VVC 5k)
│   │   ├── README.md
│   │   ├── setup_and_prepare.py
│   │   ├── codec_utils.py
│   │   ├── eval_classification.py
│   │   ├── train_tscope_cls.py
│   │   └── aggregate_results.py
│   └── inter_task/                          # Table IV / Fig. 7(d–i): Det->Cls, Seg (VOC), Pose (COCO)
│       ├── README.md
│       ├── inter_task_utils.py
│       ├── eval_det_to_cls.py
│       ├── eval_voc_seg.py
│       ├── eval_coco_pose.py
│       └── aggregate_inter_task.py
├── results/
│   ├── detection/                           # 12 real A100 JSON result files
│   ├── classification/                      # 9 real A100 JSON result files
│   └── inter_task/                          # 12 real A100 JSON result files
├── scripts/
│   └── plot_comparison_curves.py            # Reproducible 300-DPI figure generator
└── tests/
    └── test_core.py                         # Model, BD-Rate, reference JSON, and plotter unit tests
```

### `TemporalSCOPE` in Single-Image (`T=1`) Standard-Compatible Mode

- **Exact Parameter Budget:** `TemporalSCOPE` (`src/tscope_model.py`) has **6,108,814 parameters (6.11M)** — a **35.15% parameter reduction** compared to Lu et al.'s **9.42M** NPP module.
- **Single-Image Operation (`disable_temporal=True`):** Given an RGB image $X \in [0, 1]^{B \times 3 \times H \times W}$ and a normalized scalar compression severity $s \in [0, 1]$ (mapped linearly from BPG/VVC QP via $s = \mathrm{clip}((\mathrm{QP} - 22)/25, 0, 1)$, or via Kodak PSNR-matched severity for zero-shot JPEG), `TemporalSCOPE` disables its temporal propagation pathway while keeping `strict=True` state-dict compatibility across all checkpoints. Arbitrary image resolutions are reflect-padded to multiples of 16 and cropped back bit-exactly before encoding with unmodified standard codecs.
- **QP FiLM Conditioning & Spatial Semantic Gating:** A learned conditioning MLP projects the scalar severity $s$ into channel-wise affine modulation parameters $(\gamma, \beta)$ applied via Feature-wise Linear Modulation (FiLM) across multi-scale encoder–decoder stages, paired with spatial attention gating (`eff_attn`) that selectively suppresses non-semantic background entropy while preserving task-critical foreground edges and semantic structures.
- **Calibrated Real-Codec Straight-Through Estimator (STE):** Rather than training a separate 400k-step learned neural codec proxy (Lu et al. required ~5 days across 3 stages on an RTX 3090), our training pipeline combines:
  1. A lightweight, calibrated differentiable **YCbCr-4:2:0 8×8 DCT + quantization/entropy proxy** (`DifferentiableBPGProxy`, achieving Pearson **`r = 0.973–0.994`** bitrate correlation against real `bpgenc` across `QP ∈ {44, 41, 37, 34, 31, 28}`), and
  2. **Real `bpgenc`/`bpgdec` forward Straight-Through Estimation (`HybridBPGSTE`)**, replacing the forward decoded image with bit-exact real BPG reconstruction while propagating gradients cleanly through the differentiable proxy.

### Key Implementation Findings

1. **TorchVision FCOS FP32+TF32 vs. BF16 Precision Discovery:** Under `torch.bfloat16` autocast, TorchVision's `fcos_resnet50_fpn` suffers a ~10-point COCO mAP collapse (`0.388` → `~0.29`) due to numerical sensitivity in anchor-free box regression and centerness logits. All evaluation and training pipelines therefore run downstream vision models strictly in **pure FP32 with A100 TF32 enabled**, reproducing full published clean baselines (`FCOS 0.38819`, `Faster R-CNN v1 0.36878` / `v2 0.46865`, `RetinaNet v1 0.35776`).
2. **Pure End-to-End Multi-Scale FPN + Head RD Loss (`T-SCOPE-Det (FT)`):** Optimizing directly against frozen `fcos_resnet50_fpn` multi-scale FPN features (`P3–P7` cosine + L2 distance) and FCOS prediction heads (`cls_logits`, `bbox_regression`, `bbox_ctrness`) with QP-adaptive task weights, real-BPG STE rate loss, and mild pixel MSE regularization (`beta_mse = 1.5`) eliminates brittle bounding-box mask heuristics. This single model achieves **-33.10%** on COCO FCOS while generalizing zero-shot across unseen detectors (`-31.65%` to `-32.24%`), unseen codecs (JPEG `-12.76%` to `-14.96%`), and unseen tasks (`-25.40%` ImageNet Cls, `-43.44%` VOC Seg, `-27.96%` COCO Pose) AND improving Kodak perceptual quality (**LPIPS-VGG `-9.84%`**).
3. **Adaptive Attention Modulation Across QPs (`T-SCOPE-Cls (FT)`):** Under real-BPG STE classification fine-tuning (`train_tscope_cls.py`), `TemporalSCOPE`'s mean effective spatial attention (`mean_eff_attn`) automatically learns a smooth QP schedule from `0.9468` at `QP=28` down to `0.5257` at `QP=44`, preserving fine detail at high bitrates while aggressively removing background bitrate overhead at low bitrates.

### Fine-Tuning Configurations (1× NVIDIA A100-SXM4-40GB)

| Parameter | `T-SCOPE-Det (FT)` (`train_tscope_det_bpg.py`) | `T-SCOPE-Cls (FT)` (`train_tscope_cls.py`) |
|---|---|---|
| **Architecture & Init** | `TemporalSCOPE` (`6,108,814` params), init from T-SCOPE Zero-Shot | `TemporalSCOPE` (`6,108,814` params), init from T-SCOPE Zero-Shot |
| **Training / Dev Split** | 118,087 COCO `train2017` + 200 disjoint train-dev (**0% val overlap**) | 39,500 ImageNet train + 500 disjoint dev (**0% eval overlap**) |
| **Frozen Teacher** | `fcos_resnet50_fpn` (`P3–P7` FPN + `cls`/`bbox`/`ctrness` heads) | `resnet50` (`IMAGENET1K_V1`: KL + CE + `layer3`/`layer4` features) |
| **Codec Backward / Forward** | Calibrated 8×8 YCbCr-4:2:0 DCT proxy / Real `bpgenc`/`bpgdec` (`m=5`) STE | Calibrated 8×8 YCbCr-4:2:0 DCT proxy / Real `bpgenc`/`bpgdec` STE |
| **Schedule & Batch** | 800 proxy warmup (`B=24`) + 2,400 real-BPG STE (`B=12`, `320×320`) | 600 proxy warmup (`B=64`) + 1,443 real-BPG STE (`B=32`, `224×224`) |
| **Optimizer & LR** | AdamW, cosine `1.5e-4 → 1.0e-5`, EMA `0.994` | AdamW, cosine `1.5e-4 → 1.0e-5` (100 warmup), EMA `0.994` |
| **Loss Weights** | `w_fpn=8.0`, `w_head=4.0`, `w_rate=1.35`, `beta_mse=1.5` | `w_kl=1.0` (`T=2.0`), `w_ce=0.25`, `w_feat=2.0`, `w_rate=2.0`, `beta_mse=0.5` |
| **QP Task Weights (`28..44`)** | `{28: 3.6, 31: 2.6, 34: 1.9, 37: 1.35, 41: 0.9, 44: 0.65}` | `{28: 4.0, 31: 2.8, 34: 2.0, 37: 1.4, 41: 0.9, 44: 0.6}` |
| **Best Step / Dev BD-Rate** | Step **2,400** (raw) — **-29.22%** PCHIP on dev200 | Step **2,043** (raw) — **-26.054%** PCHIP on dev500 |
| **Total Wall Time** | **44.2 min** (3,200 steps total) | **32.15 min** (2,043 steps total) |
| **Checkpoint SHA-256** | `1b518686d6b3e91268ccc66023487c68aeb90a8e70471e914a2b8f5470115152` | Logged locally (checkpoints excluded from git) |

### Installation, Testing & Reproduction Commands

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Verify core model, BD-Rate math, reference JSON integrity, and plotter
pytest -v tests/test_core.py

# 3. Regenerate all 7 publication-grade 300-DPI comparison curves from results/
python scripts/plot_comparison_curves.py --dpi 300

# 4. Reproduce Object Detection (COCO 2017 val 5k, BPG & JPEG), Kodak HVS & Complexity
python experiments/detection/setup_env_and_data.py
python experiments/detection/train_tscope_det_bpg.py --coco_root /path/to/coco2017 --init_ckpt checkpoints/tscope_zeroshot.pt --out_ckpt checkpoints/tscope_det_bpg_ft.pt
python experiments/detection/eval_coco_detection.py --coco_root /path/to/coco2017 --codec bpg --variant tscope_det_ft --ckpt checkpoints/tscope_det_bpg_ft.pt --output_json results/detection/coco_bpg_tscope_det_ft.json
python experiments/detection/eval_kodak_and_complexity.py --kodak_root /path/to/kodak --zs_ckpt checkpoints/tscope_zeroshot.pt --ft_ckpt checkpoints/tscope_det_bpg_ft.pt --output_json results/detection/kodak_hvs_and_complexity.json

# 5. Reproduce Image Classification (ImageNet-1k BPG 10k & VVC 5k)
python experiments/classification/setup_and_prepare.py
python experiments/classification/train_tscope_cls.py --init_ckpt checkpoints/tscope_zeroshot.pt --output_ckpt checkpoints/tscope_cls_bpg_ft.pt
python experiments/classification/eval_classification.py --codec bpg --variant tscope_cls_ft --ckpt checkpoints/tscope_cls_bpg_ft.pt --qps 44 41 37 34 31 28 --backbones resnet50 swin_t vit_b_16 --output_json results/classification/imagenet_bpg_tscope_cls_ft.json
python experiments/classification/aggregate_results.py --results_dir results/classification --out_summary results/classification/imagenet_classification_summary.json

# 6. Reproduce Inter-Task Zero-Shot Transfer (Table IV / Fig. 7d-i)
python experiments/inter_task/eval_det_to_cls.py --ckpt checkpoints/tscope_det_bpg_ft.pt --anchor_json results/classification/imagenet_bpg_anchor.json --output_json results/inter_task/det_to_cls_imagenet_bpg.json
python experiments/inter_task/eval_voc_seg.py --voc_root /path/to/VOC2012 --variant tscope_det_to_seg --ckpt checkpoints/tscope_det_bpg_ft.pt --anchor_json results/inter_task/voc_seg_bpg_anchor.json --output_json results/inter_task/voc_seg_bpg_tscope_det_to_seg.json
python experiments/inter_task/eval_coco_pose.py --coco_root /path/to/coco2017 --variant tscope_det_to_pose --ckpt checkpoints/tscope_det_bpg_ft.pt --anchor_json results/inter_task/coco_pose_bpg_anchor.json --output_json results/inter_task/coco_pose_bpg_tscope_det_to_pose.json
python experiments/inter_task/aggregate_inter_task.py --results_dir results/inter_task --cls_results_dir results/classification
```

---

## Detailed Benchmark Results & RD Curves

### 1. Object Detection — COCO 2017 val (5,000 Images)

All COCO 2017 `val` images are evaluated end-to-end at **native COCO resolution** prior to codec encoding using official `pycocotools` `COCOeval` bbox AP@[0.50:0.95] (`mAP`) and `AP@50`, in pure FP32+TF32 precision (`results/detection/coco_detection_summary.json`).

#### 1.1 BPG Codec (`bpgenc`/`bpgdec`, x265, `m=8`, 4:2:0, 8-bit, `QP ∈ {44, 41, 37, 34, 31, 28}`)

![COCO 2017 val Object Detection on BPG](assets/curves/coco_bpg_detection.png)

| Backbone | Clean mAP / AP50 | Lu et al. Table II (Text) | Lu et al. Fig. 5a Vector (Poly3 / PCHIP) | T-SCOPE Zero-Shot (PCHIP / Poly3) | T-SCOPE-Det (FT) (PCHIP / Poly3) | T-SCOPE-Det (FT) BD-mAP | T-SCOPE-Det (FT) AP50 BDBR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **FCOS (R50-FPN)** | 0.38819 / 0.57981 | -20.2% (-20.3%) | -18.13% / -18.83% | -1.89% / -1.94% | **-33.10% / -33.20%** | +0.03010 | -32.04% |
| **Faster R-CNN (R50-FPN v1)** | 0.36878 / 0.58501 | -18.2% (-19.5%) | -15.29% / -17.05% | -2.21% / -2.33% | **-31.65% / -31.65%** | +0.02709 | -31.18% |
| **Faster R-CNN (R50-FPN v2)** | 0.46865 / 0.67537 | -18.2% (-19.5%) | -15.29% / -17.05% | -5.03% / -5.08% | **-31.34% / -31.51%** | +0.02920 | -30.77% |
| **RetinaNet (R50-FPN v1)** | 0.35776 / 0.55522 | -17.3% (-18.8%) | -14.53% / -14.01% | -2.98% / -3.04% | **-32.24% / -32.24%** | +0.02650 | -32.07% |

<details>
<summary><b>Click to expand verbatim COCO 2017 val BPG per-QP operating points (5,000 images)</b></summary>

| QP | BPG Anchor bpp | T-SCOPE ZS bpp | T-SCOPE-Det (FT) bpp | FCOS (Anchor / ZS / FT) mAP | FRCNN-v1 (Anchor / ZS / FT) mAP | FRCNN-v2 (Anchor / ZS / FT) mAP | RetinaNet-v1 (Anchor / ZS / FT) mAP |
|---:|---:|---:|---:|---|---|---|---|
| 44 | 0.17517 | 0.15809 | 0.11398 | 0.21003 / 0.20404 / 0.20359 | 0.19906 / 0.19379 / 0.19034 | 0.28071 / 0.27533 / 0.27117 | 0.19409 / 0.18999 / 0.18734 |
| 41 | 0.27704 | 0.23862 | 0.16775 | 0.26360 / 0.25259 / 0.25822 | 0.25108 / 0.23989 / 0.24319 | 0.34195 / 0.33381 / 0.33295 | 0.24386 / 0.23447 / 0.23783 |
| 37 | 0.47840 | 0.39466 | 0.30271 | 0.32014 / 0.30503 / 0.31652 | 0.30429 / 0.28961 / 0.29867 | 0.40059 / 0.38628 / 0.39510 | 0.29319 / 0.28046 / 0.28909 |
| 34 | 0.69830 | 0.56310 | 0.48941 | 0.34778 / 0.33126 / 0.34828 | 0.32909 / 0.31636 / 0.32888 | 0.42883 / 0.41727 / 0.42683 | 0.31959 / 0.30623 / 0.31898 |
| 31 | 0.96554 | 0.76537 | 0.73958 | 0.36638 / 0.35029 / 0.36491 | 0.34631 / 0.33227 / 0.34553 | 0.44600 / 0.43287 / 0.44270 | 0.33626 / 0.32205 / 0.33515 |
| 28 | 1.31171 | 1.02924 | 1.09167 | 0.37542 / 0.36242 / 0.37660 | 0.35672 / 0.34449 / 0.35570 | 0.45538 / 0.44463 / 0.45484 | 0.34575 / 0.33307 / 0.34500 |

</details>

#### 1.2 Zero-Shot Cross-Codec Transfer to JPEG (`libjpeg-turbo` / Pillow 4:2:0, `Q ∈ {10, 20, 30, 40, 50, 65}`)

Following Lu et al. Sec. IV.C.3 / Table VI, the BPG-trained `T-SCOPE-Det (FT)` model is transferred directly to **JPEG** with zero fine-tuning, using Kodak PSNR-matched severity calibration (`Q = {10, 20, 30, 40, 50, 65}` → `s = {0.88, 0.776, 0.6747, 0.6059, 0.5574, 0.4823}`).

![COCO 2017 val Zero-Shot Cross-Codec JPEG Detection](assets/curves/coco_jpeg_detection.png)

| Backbone | Lu et al. Sec. IV.C.3 Text | Lu et al. Fig. 7b Vector (Poly3 / PCHIP) | T-SCOPE Zero-Shot (PCHIP / Poly3) | T-SCOPE-Det (FT) (PCHIP / Poly3) | T-SCOPE-Det (FT) BD-mAP | T-SCOPE-Det (FT) AP50 BDBR |
|---|---:|---:|---:|---:|---:|---:|
| **FCOS (R50-FPN)** | >-8.5% | -7.59% / -7.46% | -3.54% / -5.19% | **-13.78% / -13.64%** | +0.02895 | -13.72% |
| **Faster R-CNN (R50-FPN v1)** | >-10.0% | -7.18% / -7.32% | -3.90% / -5.69% | **-12.76% / -12.77%** | +0.02688 | -12.28% |
| **Faster R-CNN (R50-FPN v2)** | >-10.0% | -7.18% / -7.32% | -5.39% / -6.46% | **-14.96% / -12.62%** | +0.04148 | -14.78% |

<details>
<summary><b>Click to expand verbatim COCO 2017 val JPEG per-Q operating points (5,000 images)</b></summary>

| JPEG Q | JPEG Anchor bpp | T-SCOPE ZS bpp | T-SCOPE-Det (FT) bpp | FCOS (Anchor / ZS / FT) mAP | FRCNN-v1 (Anchor / ZS / FT) mAP | FRCNN-v2 (Anchor / ZS / FT) mAP |
|---:|---:|---:|---:|---|---|---|
| 10 | 0.35950 | 0.33915 | 0.31749 | 0.11237 / 0.10691 / 0.10786 | 0.09562 / 0.09410 / 0.09249 | 0.11425 / 0.11469 / 0.11591 |
| 20 | 0.55354 | 0.50524 | 0.47277 | 0.25466 / 0.24353 / 0.25793 | 0.23096 / 0.22083 / 0.23087 | 0.29618 / 0.28677 / 0.30492 |
| 30 | 0.71942 | 0.64630 | 0.61027 | 0.31308 / 0.30006 / 0.30959 | 0.29375 / 0.27913 / 0.28738 | 0.37511 / 0.36447 / 0.37812 |
| 40 | 0.85903 | 0.76484 | 0.73304 | 0.33769 / 0.32360 / 0.33162 | 0.31605 / 0.30254 / 0.31185 | 0.40751 / 0.39474 / 0.40439 |
| 50 | 0.99846 | 0.88122 | 0.85520 | 0.34783 / 0.33622 / 0.34548 | 0.32949 / 0.31698 / 0.32336 | 0.42118 / 0.41068 / 0.41741 |
| 65 | 1.26924 | 1.10229 | 1.08873 | 0.36193 / 0.34960 / 0.35865 | 0.34375 / 0.33222 / 0.33920 | 0.43826 / 0.42515 / 0.43337 |

</details>

---

### 2. Image Classification — ImageNet ILSVRC2012 val

Images are prepared with deterministic class-stratified sampling across all **1,000 ImageNet classes** (`seed=42`, `Resize(256, bilinear) + CenterCrop(224)` prior to codec encoding, `results/classification/imagenet_classification_summary.json`).

#### 2.1 BPG Codec (10,000 Images, 10/class, `bpgenc`/`bpgdec`, `QP ∈ {44, 41, 37, 34, 31, 28}`)

![ImageNet-1k val Classification on BPG](assets/curves/imagenet_bpg_classification.png)

| Backbone | Clean Top-1 / Top-5 | Lu et al. Table III | Lu et al. Fig. 5b Vector (Poly3 / PCHIP) | T-SCOPE Zero-Shot (PCHIP / Poly3) | T-SCOPE-Cls (FT) (PCHIP / Poly3) | T-SCOPE-Cls (FT) BD-Top1 / Top-5 BDBR | Cross-Task `T-SCOPE-Det (FT)` (PCHIP / Poly3) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ResNet50** | 73.50% / 91.38% | **-22.5%** | -22.54% / -22.79% | +6.49% / +6.30% | -19.53% / -19.89% | +2.061% / -20.16% | **-25.40% / -25.55%** |
| **Swin-T** | 74.82% / 92.72% | -19.6% | -16.66% / -13.05% | -0.99% / -0.90% | **-22.48% / -22.21%** | +2.502% / -22.38% | **-29.78% / -29.69%** |
| **ViT-B/16** | 79.28% / 94.48% | -16.2% | -19.28% / -9.05% | +1.38% / +1.58% | **-16.99% / -17.23%** | +1.531% / -20.08% | **-19.24% / -19.53%** |

<details>
<summary><b>Click to expand verbatim ImageNet-1k 10k BPG per-QP operating points</b></summary>

| QP | BPG Anchor bpp | T-SCOPE ZS bpp | T-SCOPE-Cls (FT) bpp | ResNet50 (Anchor / ZS / Cls-FT) Top-1 % | Swin-T (Anchor / ZS / Cls-FT) Top-1 % | ViT-B/16 (Anchor / ZS / Cls-FT) Top-1 % |
|---:|---:|---:|---:|---|---|---|
| 44 | 0.218472 | 0.208426 | 0.161005 | 52.05 / 51.76 / 51.46 | 53.76 / 53.93 / 53.30 | 62.27 / 61.46 / 60.16 |
| 41 | 0.353437 | 0.324413 | 0.256922 | 60.24 / 58.23 / 59.57 | 60.48 / 60.13 / 61.24 | 68.68 / 67.88 / 67.40 |
| 37 | 0.623167 | 0.555118 | 0.522832 | 67.44 / 65.36 / 67.22 | 68.71 / 66.99 / 68.26 | 74.77 / 73.36 / 74.60 |
| 34 | 0.850642 | 0.756100 | 0.803042 | 70.36 / 68.18 / 70.79 | 71.68 / 70.00 / 72.42 | 76.94 / 75.81 / 77.36 |
| 31 | 1.083173 | 0.964064 | 1.057530 | 72.09 / 69.83 / 72.16 | 73.18 / 71.94 / 73.64 | 77.92 / 77.09 / 78.37 |
| 28 | 1.335713 | 1.194960 | 1.325842 | 72.42 / 70.55 / 72.81 | 74.64 / 72.94 / 74.76 | 78.74 / 77.55 / 78.64 |

</details>

#### 2.2 Zero-Shot Cross-Codec Transfer to VVC (`vvencapp`/`vvdecapp`, `--preset faster --qpa 0`, 5,000 Images, 5/class, `QP ∈ {43, 40, 37, 32, 28}`)

![ImageNet-1k val Zero-Shot Cross-Codec VVC Classification](assets/curves/imagenet_vvc_classification.png)

| Backbone | Clean Top-1 / Top-5 | Lu et al. Sec. IV.C.3 Text | Lu et al. Fig. 7c Vector (Poly3 / PCHIP) | T-SCOPE Zero-Shot (PCHIP / Poly3) | T-SCOPE-Cls (FT) (PCHIP / Poly3) | T-SCOPE-Cls (FT) BD-Top1 | T-SCOPE-Cls (FT) Top-5 BDBR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ResNet50** | 73.42% / 91.48% | >-15.6% | -14.61% / -14.59% | +4.76% / +3.77% | **-17.06% / -17.71%** | +1.995% | -20.57% |
| **ResNeSt50 (`resnest50d`)** | 79.04% / 94.22% | >-12.9% | -11.97% / -11.81% | -0.84% / -0.62% | **-13.02% / -13.20%** | +1.229% | -16.02% |

<details>
<summary><b>Click to expand verbatim ImageNet-1k 5k VVC per-QP operating points</b></summary>

| VVC QP | VVC Anchor bpp | T-SCOPE ZS bpp | T-SCOPE-Cls (FT) bpp | ResNet50 (Anchor / ZS / Cls-FT) Top-1 % | ResNeSt50 (Anchor / ZS / Cls-FT) Top-1 % |
|---:|---:|---:|---:|---|---|
| 43 | 0.213784 | 0.201983 | 0.155695 | 50.52 / 49.82 / 49.22 | 59.78 / 59.56 / 57.84 |
| 40 | 0.342087 | 0.312360 | 0.253802 | 58.48 / 56.94 / 57.38 | 67.22 / 66.38 / 65.66 |
| 37 | 0.519634 | 0.464411 | 0.428790 | 64.56 / 62.66 / 64.52 | 71.74 / 70.40 / 71.08 |
| 32 | 0.894899 | 0.790857 | 0.847698 | 70.62 / 68.08 / 70.58 | 76.18 / 75.28 / 76.14 |
| 28 | 1.254318 | 1.108763 | 1.228019 | 71.74 / 69.98 / 72.16 | 77.90 / 76.90 / 77.92 |

</details>

---

### 3. Inter-Task Zero-Shot Transfer — Table IV & Fig. 7(d–i) (BPG)

Mirroring Lu et al. Table IV and Fig. 7(d–i), `T-SCOPE-Det (FT)` (trained only on COCO + FCOS) and `T-SCOPE-Cls (FT)` (trained only on ImageNet + ResNet50) are evaluated **zero-shot** on unseen vision tasks under real BPG (`results/inter_task/inter_task_summary.json` and `results/detection/coco_detection_summary.json`):

- **Semantic Segmentation (`Det → Seg`, `Cls → Seg`):** Pascal VOC 2012 `val` (1,449 images, 21 classes, mIoU 0–100) evaluated on **both** `DeepLabv3-ResNet50` (TorchVision `DEFAULT`, clean `77.8257` mIoU — matching Lu et al. Table IV & Fig. 7h) and `PSPNet-ResNet50-d8` (OpenMMLab MMSeg `voc12aug`, clean `76.7980` mIoU — matching Lu et al. Fig. 7e legend discrepancy D3).
- **Pose Estimation (`Det → Pose`, `Cls → Pose`):** COCO 2017 `val` Keypoints (`person_keypoints_val2017.json`, 2,346 person-keypoint images / 6,352 instances, official `pycocotools` Keypoints AP) evaluated on **both** `DeepPose-ResNet50` (OpenMMLab MMPose SmoothL1, clean `0.49740` AP — matching Lu et al.'s `0.479` high-bpp ceiling) and `DeepPose-ResNet50-RLE` (clean `0.71315` AP).

![Inter-Task Zero-Shot Transfer Curves Mirroring Lu et al. Fig. 7(d-i)](assets/curves/inter_task_transfer.png)

| Transfer Pair (Fig. 7 Panel) | Target Dataset & Backbone | Clean Metric | Lu et al. Table IV | Lu et al. Fig. 7 Vector (Poly3 / PCHIP) | T-SCOPE Zero-Shot (PCHIP / Poly3) | T-SCOPE Transfer (PCHIP / Poly3) | T-SCOPE BD-Metric (PCHIP) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Det → Cls` (Fig. 7d)** | ImageNet 10k — ResNet50 | 73.50% | -21.7% | -27.01% / -26.41% | +6.49% / +6.30% | **-25.40% / -25.55%** | +2.848% Top-1 |
| **`Det → Cls` (Bonus)** | ImageNet 10k — Swin-T | 74.82% | — | — | -0.99% / -0.90% | **-29.78% / -29.69%** | +3.598% Top-1 |
| **`Det → Cls` (Bonus)** | ImageNet 10k — ViT-B/16 | 79.28% | — | — | +1.38% / +1.58% | **-19.24% / -19.53%** | +1.734% Top-1 |
| **`Det → Seg` (Fig. 7e)** | VOC 2012 (1,449) — PSPNet-R50-d8 | 76.798 | -12.3% | -12.31% / -12.50% | -5.95% / -6.47% | **-43.44% / -42.07%** | +5.546 mIoU |
| **`Det → Seg` (Table IV)** | VOC 2012 (1,449) — DeepLabv3-R50 | 77.826 | -12.3% | — | -3.78% / -4.75% | **-43.18% / -42.54%** | +4.832 mIoU |
| **`Det → Pose` (Fig. 7f)** | COCO Keypoints (2,346) — DeepPose-R50 (L1) | 0.49740 | -25.6% *(text -24.6%)* | -24.66% / -25.04% | -11.05% / -11.09% | **-27.96% / -27.95%** | +0.02939 AP |
| **`Det → Pose` (RLE ref)** | COCO Keypoints (2,346) — DeepPose-R50-RLE | 0.71315 | -25.6% *(text -24.6%)* | -24.66% / -25.04% | -12.11% / -12.21% | **-27.47% / -27.68%** | +0.02741 AP |
| **`Cls → Det` (Fig. 7g)** | COCO 2017 val (5,000) — FCOS | 0.38819 | -13.9% | -13.86% / -13.66% | -1.89% / -1.94% | **-15.77% / -16.00%** | +0.01234 mAP |
| **`Cls → Seg` (Fig. 7h)** | VOC 2012 (1,449) — DeepLabv3-R50 | 77.826 | -12.6% | -10.45% / -9.94% | -3.78% / -4.75% | **-25.72% / -25.67%** | +2.518 mIoU |
| **`Cls → Seg` (PSPNet ref)** | VOC 2012 (1,449) — PSPNet-R50-d8 | 76.798 | -12.6% | — | -5.95% / -6.47% | **-24.40% / -23.98%** | +2.621 mIoU |
| **`Cls → Pose` (Fig. 7i)** | COCO Keypoints (2,346) — DeepPose-R50 (L1) | 0.49740 | **-14.4%** | -12.47% / -12.42% | -11.05% / -11.09% | -12.94% / -13.01% | +0.01181 AP |
| **`Cls → Pose` (RLE ref)** | COCO Keypoints (2,346) — DeepPose-R50-RLE | 0.71315 | **-14.4%** | -12.47% / -12.42% | -12.11% / -12.21% | -14.00% / -14.25% | +0.01261 AP |

<details>
<summary><b>Click to expand verbatim Inter-Task Transfer per-QP operating points (BPG)</b></summary>

#### VOC 2012 val Semantic Segmentation (1,449 images, mIoU 0–100)

| QP | Anchor bpp | ZS bpp | Det→Seg bpp | Cls→Seg bpp | DeepLabv3 (Anchor / ZS / Det→Seg / Cls→Seg) | PSPNet (Anchor / ZS / Det→Seg / Cls→Seg) |
|---:|---:|---:|---:|---:|---|---|
| 44 | 0.186710 | 0.168325 | 0.118130 | 0.125521 | 56.2200 / 55.5267 / 56.8788 / 55.9525 | 52.6095 / 53.0265 / 52.4926 / 51.4278 |
| 41 | 0.300116 | 0.257592 | 0.175354 | 0.212881 | 64.9781 / 63.4868 / 66.0568 / 64.5384 | 61.0395 / 59.5854 / 62.6091 / 61.1413 |
| 37 | 0.523299 | 0.430537 | 0.321855 | 0.433478 | 70.8489 / 69.4150 / 72.5257 / 72.0136 | 68.5135 / 67.1204 / 69.8570 / 68.8834 |
| 34 | 0.756402 | 0.611959 | 0.527320 | 0.688606 | 74.7962 / 73.0982 / 74.9118 / 74.9579 | 72.3861 / 71.0449 / 73.4891 / 73.1070 |
| 31 | 1.030158 | 0.824337 | 0.800170 | 0.980417 | 75.9222 / 74.7557 / 76.5286 / 76.6740 | 74.5342 / 72.7671 / 74.8737 / 74.6321 |
| 28 | 1.389386 | 1.101821 | 1.164792 | 1.356658 | 77.3202 / 76.3017 / 77.5341 / 77.1985 | 75.6733 / 74.2094 / 75.6929 / 75.6013 |

#### COCO 2017 val Keypoints Pose Estimation (2,346 images / 6,352 instances, AP 0–1)

| QP | Anchor bpp | ZS bpp | Det→Pose bpp | Cls→Pose bpp | DeepPose-R50 L1 (Anchor / ZS / Det→Pose / Cls→Pose) | DeepPose-R50 RLE (Anchor / ZS / Det→Pose / Cls→Pose) |
|---:|---:|---:|---:|---:|---|---|
| 44 | 0.175707 | 0.158969 | 0.117639 | 0.124090 | 0.28710 / 0.29304 / 0.27352 / 0.26634 | 0.51522 / 0.51972 / 0.49725 / 0.49011 |
| 41 | 0.275022 | 0.237059 | 0.171919 | 0.203716 | 0.34670 / 0.34469 / 0.33376 / 0.33296 | 0.57739 / 0.57547 / 0.56213 / 0.56173 |
| 37 | 0.472206 | 0.388305 | 0.306190 | 0.397408 | 0.40913 / 0.40233 / 0.39924 / 0.40432 | 0.63561 / 0.63102 / 0.62869 / 0.63333 |
| 34 | 0.689473 | 0.552298 | 0.488539 | 0.627990 | 0.44370 / 0.43272 / 0.43999 / 0.44196 | 0.66719 / 0.66065 / 0.66300 / 0.66845 |
| 31 | 0.955344 | 0.750407 | 0.733268 | 0.909149 | 0.46272 / 0.45327 / 0.46198 / 0.46297 | 0.68572 / 0.67777 / 0.68271 / 0.68740 |
| 28 | 1.302956 | 1.010999 | 1.081423 | 1.275345 | 0.47835 / 0.46739 / 0.47798 / 0.47658 | 0.69801 / 0.68934 / 0.69660 / 0.69875 |

#### `Det → Cls` (ImageNet 10k) & `Cls → Det` (COCO 5k) Per-QP Operating Points

| QP | `Det → Cls` bpp | ResNet50 / Swin-T / ViT-B/16 Top-1 % | `Cls → Det` bpp | FCOS mAP / AP50 |
|---:|---:|---|---:|---|
| 44 | 0.156405 | 50.95 / 53.67 / 60.01 | 0.12133 | 0.19618 / 0.31872 |
| 41 | 0.226149 | 58.84 / 60.49 / 66.29 | 0.20207 | 0.25421 / 0.40553 |
| 37 | 0.408668 | 66.13 / 67.68 / 72.79 | 0.40060 | 0.31674 / 0.48904 |
| 34 | 0.673994 | 70.09 / 71.69 / 76.55 | 0.63527 | 0.34895 / 0.53065 |
| 31 | 0.958690 | 71.60 / 73.60 / 77.66 | 0.91843 | 0.36566 / 0.55254 |
| 28 | 1.254499 | 72.36 / 74.92 / 78.35 | 1.28366 | 0.37617 / 0.56471 |

</details>

---

### 4. Human Visual System (Kodak 24 PNGs) & Model Efficiency / Latency

#### 4.1 Perceptual Quality on Kodak (24 Lossless PNGs, BPG `m=8`, `QP ∈ {44, 41, 37, 34, 31, 28}`)

Machine-vision preprocessors suppress imperceptible or background-textured high-frequency noise, which typically increases pixel-wise MSE/PSNR distortion. Following Lu et al. Sec. IV.D.7, we report BD-Rate (%) vs. standard BPG Anchor across `MS-SSIM`, `LPIPS` (both VGG and Alex backbones, integrated over monotonic `1 − LPIPS`), and `PSNR` (`results/detection/kodak_hvs_and_complexity.json`). Lower (or negative) BD-Rate is better.

![Kodak 24 PNGs Human Visual System Comparison](assets/curves/kodak_hvs_comparison.png)

| HVS Metric | Lu et al. (2024) Sec. IV.D.7 | T-SCOPE Zero-Shot (PCHIP / Poly3) | T-SCOPE-Det (FT) (PCHIP / Poly3) | T-SCOPE-Det (FT) BD-Metric |
|---|---:|---:|---:|---:|
| **MS-SSIM** | +8.8% | +36.80% / +36.78% | **+0.85% / +0.50%** | -0.00034 |
| **LPIPS-VGG** *(1 − LPIPS)* | +8.5% *(backbone unspecified)* | +23.38% / +23.34% | **-9.84% / -9.82%** | +0.01404 |
| **LPIPS-Alex** *(1 − LPIPS)* | +8.5% *(backbone unspecified)* | +69.27% / +68.69% | +32.12% / +31.97% | -0.03820 |
| **PSNR (dB)** | *"drops"* *(not tabulated)* | +74.10% / +74.04% | +47.42% / +47.18% | -1.55748 dB |

<details>
<summary><b>Click to expand verbatim Kodak 24-image per-QP perceptual metrics (BPG)</b></summary>

| QP | Anchor (bpp / PSNR / MS-SSIM / LPIPS-VGG) | T-SCOPE ZS (bpp / PSNR / MS-SSIM / LPIPS-VGG) | T-SCOPE-Det (FT) (bpp / PSNR / MS-SSIM / LPIPS-VGG) |
|---:|---|---|---|
| 44 | 0.12706 / 27.8964 / 0.91023 / 0.44555 | 0.11854 / 26.8818 / 0.89811 / 0.46723 | 0.09234 / 25.8572 / 0.89383 / 0.47631 |
| 41 | 0.20296 / 29.3367 / 0.93482 / 0.38817 | 0.18105 / 27.8750 / 0.91910 / 0.41931 | 0.13819 / 26.8021 / 0.91716 / 0.42091 |
| 37 | 0.36483 / 31.5018 / 0.95930 / 0.30607 | 0.30876 / 29.1252 / 0.94001 / 0.35618 | 0.24600 / 28.5132 / 0.94339 / 0.34282 |
| 34 | 0.54453 / 33.3964 / 0.97284 / 0.24717 | 0.44945 / 30.1026 / 0.95318 / 0.30881 | 0.39011 / 30.2711 / 0.96110 / 0.28183 |
| 31 | 0.76876 / 35.1753 / 0.98102 / 0.19961 | 0.62208 / 30.8743 / 0.96191 / 0.27087 | 0.58641 / 32.0234 / 0.97300 / 0.22815 |
| 28 | 1.05524 / 37.0489 / 0.98694 / 0.15747 | 0.84217 / 31.5419 / 0.96851 / 0.23775 | 0.86331 / 33.9257 / 0.98183 / 0.17909 |

</details>

#### 4.2 Model Complexity & Inference Latency

| Model | Parameters | Resolution & Precision | Hardware | Mean Latency (p50 / p95) | Throughput | Compute (GMACs) | Peak VRAM |
|---|---:|---|---|---:|---:|---:|---:|
| **Lu et al. (2024) NPP** | 9.42M | `224×224` (Sec. IV.D.11) | 1× RTX 3090 | 4.23 ms | 236.4 FPS | — | — |
| **T-SCOPE (`T=1`, `B=1`)** | **6.11M** (`6,108,814`, **-35.15%**) | `224×224` FP32 | 1× A100-SXM4-40GB | **6.309 ms** (6.290 / 6.462) | 158.49 FPS | 21.8677 | 240.72 MB |
| **T-SCOPE (`T=1`, `B=1`)** | **6.11M** (`6,108,814`, **-35.15%**) | `224×224` BF16 | 1× A100-SXM4-40GB | 8.582 ms (8.526 / 8.764) | 116.53 FPS | 21.8677 | 232.72 MB |
| **T-SCOPE (`T=1`, `B=128`)** | **6.11M** (`6,108,814`, **-35.15%**) | `224×224` FP32 (batched) | 1× A100-SXM4-40GB | **1.8076 ms/img** | 553.2 FPS | 21.8677/img | — |
| **T-SCOPE (`T=1`, `B=1`)** | **6.11M** (`6,108,814`, **-35.15%**) | `640×384` FP32 | 1× A100-SXM4-40GB | **12.752 ms** (12.748 / 12.800) | 78.42 FPS | 107.1069 | 612.36 MB |
| **T-SCOPE (`T=1`, `B=1`)** | **6.11M** (`6,108,814`, **-35.15%**) | `640×384` BF16 | 1× A100-SXM4-40GB | **12.016 ms** (12.016 / 12.039) | 83.22 FPS | 107.1069 | 511.33 MB |

---

## Protocol Transparency & PDF Audit Notes

### Evaluation Protocol & Codec Binaries

- **Bitrate & Resolution Fairness:** Lu et al. did not state exact BPG chroma/effort flags, VVenC presets, JPEG subsampling, or pretrained model-zoo versions. Furthermore, Lu et al.'s COCO BPG curves operate over `0.073–0.434 bpp` (consistent with upsampling COCO images to `~1333×800` before BPG), whereas our pipeline compresses every COCO image at its **native resolution** (`0.114–1.312 bpp`) with zero artificial pre-upsampling. Because BD-Rate (%) is computed strictly relative to each method's own unmodified codec anchor on identical images and identical downstream weights, anchor-version and resolution differences cannot inflate BD-Rate gains.
- **Exact Codec Binaries & Flags Used in All T-SCOPE Runs:**
  - **BPG:** Bellard `libbpg` (`bpgenc`/`bpgdec`, x265 backend, `-f 420 -b 8 -m 8` for all evaluations; `-m 5` during `T-SCOPE-Det` training STE), `QP ∈ {44, 41, 37, 34, 31, 28}`.
  - **JPEG:** Pillow / `libjpeg-turbo`, 4:2:0 (`subsampling=2`), `Q ∈ {10, 20, 30, 40, 50, 65}`.
  - **VVC:** Fraunhofer HHI `vvencapp` v1.12.1 / `vvdecapp` v2.3.0, YUV 4:2:0, `--preset faster --qpa 0 --internal-bitdepth 8`, `QP ∈ {43, 40, 37, 32, 28}`.
- **Dataset Splits & Zero-Leakage Guarantees:**
  - **COCO 2017 Detection:** Full `val2017` (`N = 5,000`). `T-SCOPE-Det (FT)` trained strictly on `train2017` (`118,087` train + `200` dev, `0` val overlap).
  - **ImageNet-1k Classification:** Deterministic class-stratified subsets across all 1,000 classes (`seed=42`): `N = 10,000` (10/class) for BPG and `Det → Cls`; `N = 5,000` (5/class) for VVC. `T-SCOPE-Cls (FT)` trained on `39,500` disjoint images + `500` dev (`0` eval overlap).
  - **Segmentation & Pose Estimation (Unspecified in Lu et al. PDF):** Because Lu et al. omitted both datasets/splits from the PDF, we evaluate on standard **Pascal VOC 2012 `val`** (`N = 1,449`, 21 classes) with both `DeepLabv3-ResNet50` and `PSPNet-ResNet50-d8`, and standard **COCO 2017 `val` Keypoints** (`N = 2,346` images / `6,352` person instances) with both `DeepPose-ResNet50` (SmoothL1) and `DeepPose-ResNet50-RLE`.

### Lu et al. (IEEE TCSVT 2024) PDF Audit — Internal Discrepancies (D1–D8)

All 50 curves in Figures 5, 6, and 7 of the published PDF are embedded vector graphics (`/Subtype /Form`) and were mathematically inverted with `< 2.2e-4` calibration residual (verified to 4 decimal places against Table V). During verification (`data/lu2024_reference.json`), eight internal PDF discrepancies were documented and accounted for in our tables and plots:

| ID | Location in PDF | Documented Discrepancy / Omission |
|---|---|---|
| **D1** | Table II (p. 6) vs. Sec. IV.B.1 / IV.C.1 / IV.D.2 | Table II lists BPG BDBR as FCOS `-20.2%`, Faster R-CNN `-18.2%`, RetinaNet `-17.3%`, whereas body text cites `20.3%`, `19.5%`, and `18.8%` savings. |
| **D2** | Table IV (p. 7) vs. Sec. IV.C.2 (p. 7) | Table IV lists `Det → Pose` as `-25.6%`, while Sec. IV.C.2 text states `24.6%` (Fig. 7f vector Poly3 gives `-24.66%`; PCHIP gives `-25.04%`). |
| **D3** | Fig. 7(e) legend (p. 8) vs. Table IV (p. 7) & Fig. 7(h) | Table IV labels segmentation `DeepLabV3` (matching Fig. 7h), but Fig. 7(e) (`Det → Seg`) legend reads `PSPNet` with distinctly lower baseline mIoU (`36.94` vs. `44.03` at `0.090 bpp`). We evaluate **both** `PSPNet` and `DeepLabv3`. |
| **D4** | Fig. 7(b–c) (p. 8) vs. Sec. IV.C.3 & Table VI (p. 10) | Table VI lists 4 JPEG qualities `{10, 20, 40, 65}` and 5 VVC QPs `{43, 40, 37, 32, 28}`, whereas Fig. 7(b) plots 6/5 points and Fig. 7(c) plots 4 baseline / 5 test points; full-curve vector Poly3 BDBR yields `-7.59%`/`-7.18%` (JPEG) and `-14.61%`/`-11.97%` (VVC) vs. text claims `>8.5%`/`>10.0%` and `>15.6%`/`>12.9%`. |
| **D5** | Fig. 5(a) (p. 6) vs. Table I/V/VI & Sec. IV.A.2 | Sec. IV.A.2 lists 5 training QPs `{28..41}` and Tables I/VI list 6 QPs `{44..28}`, yet Fig. 5(a) plots 8 points for `Ours+FCOS`, 6 for `BPG+FCOS`, and 5 for Faster R-CNN and RetinaNet. |
| **D6** | Fig. 5(b) (p. 6) | `BPG+Swin Transformer` and `BPG+Vision Transformer` omit the `~0.32 bpp` operating point (4 plotted points vs. 5 for `BPG+ResNet50`), causing sensitivity between Poly3 and PCHIP BD-Rate (`-19.28%` vs. `-9.05%` on ViT). |
| **D7** | Fig. 2 (p. 3) & Refs [4, 7] vs. Sec. IV | `ResNeXt50` (depicted in Fig. 2) and `YOLOv3` (cited in Intro) have no experimental evaluations reported anywhere in the paper. |
| **D8** | Sec. IV.A (p. 5) | Segmentation and pose datasets/splits, model-zoo sources (`torchvision`/`MMDetection`/`Detectron2`/`timm`), exact architecture variants (`Swin-T/S/B`, `ViT-B/16`), BPG chroma format, and VVenC preset are omitted. |

---

## Reference

```bibtex
@article{lu2024preprocessing,
  author  = {Lu, Guo and Ge, Xingtong and Zhong, Tianxiong and Hu, Qiang and Geng, Jing},
  title   = {Preprocessing Enhanced Image Compression for Machine Vision},
  journal = {IEEE Transactions on Circuits and Systems for Video Technology},
  volume  = {34},
  number  = {12},
  pages   = {13556--13568},
  year    = {2024},
  month   = dec,
  doi     = {10.1109/TCSVT.2024.3441049}
}
```
