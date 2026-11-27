# T-SCOPE Object Detection (COCO 2017 val), Inter-Task (`Cls -> Det`), Kodak HVS & Complexity Benchmarks

Reproducible scripts comparing **T-SCOPE** (`TemporalSCOPE`, exact `6,108,814`-param architecture) against **Lu et al. (IEEE TCSVT 2024)** (*"Preprocessing Enhanced Image Compression for Machine Vision"*) on:

1. **COCO 2017 val (full 5,000 images) — Real Bellard BPG (`bpgenc`/`bpgdec`, x265, `m=8`, `4:2:0`, 8-bit, `QP ∈ {44, 41, 37, 34, 31, 28}`):**
   - Backbones: `FCOS (ResNet50-FPN)`, `Faster R-CNN (ResNet50-FPN v1 & v2)`, `RetinaNet (ResNet50-FPN v1)`
   - Variants: `BPG Anchor`, `T-SCOPE v3 Zero-Shot` (`tscope_soup_full_tscope.pt`), `T-SCOPE-Det (FT)` (`tscope_det_bpg_ft.pt`), and Inter-Task Zero-Shot `T-SCOPE-Cls -> Det (FCOS)` (`tscope_cls_bpg_ft.pt`).
2. **COCO 2017 val (full 5,000 images) — Real JPEG (`libjpeg-turbo` / Pillow 4:2:0, `Q ∈ {10, 20, 30, 40, 50, 65}`):**
   - Backbones: `FCOS (ResNet50-FPN)`, `Faster R-CNN (ResNet50-FPN v1 & v2)`
   - Variants: `JPEG Anchor`, `T-SCOPE v3 Zero-Shot`, `T-SCOPE-Det (FT)` (zero-shot cross-codec transfer using Kodak PSNR-matched severity mapping).
3. **Kodak (24 lossless PNG images) HVS Perceptual Quality (`PSNR`, `MS-SSIM`, `LPIPS-Alex`, `LPIPS-VGG`) & A100 Complexity/Latency (`224×224` & `640×384`).**

## Scripts
- `setup_env_and_data.py`: Builds Bellard `libbpg` from source, downloads COCO 2017 (`val2017`, `train2017`, `annotations`) and Kodak (24 PNGs), calibrates BPG/JPEG bpp & Kodak PSNR.
- `codecs_and_metrics.py`: Real `bpgenc`/`bpgdec` (RAM-disk `/dev/shm` parallelized), real Pillow/`libjpeg-turbo` JPEG, `TemporalSCOPE` single-image reflect-pad wrapper, and exact JCTVC-E137 PCHIP + VCEG-M33 cubic `poly3` BD-Rate / BD-Metric calculators.
- `eval_coco_detection.py`: Full 5,000-image COCO 2017 val evaluator (pure FP32 with A100 TF32 enabled; async CPU/GPU chunk pipelining; official `pycocotools` COCOeval).
- `train_tscope_det_bpg.py`: Pure end-to-end machine-vision RD fine-tuning of `TemporalSCOPE` on 118,087 disjoint COCO `train2017` images (+ 200 disjoint train-dev monitor images, 0% overlap with `val2017`) using frozen TorchVision `fcos_resnet50_fpn` FPN + head (`cls_logits`, `bbox_regression`, `bbox_ctrness`) + calibrated YCbCr-4:2:0 8×8 DCT proxy backward + real `bpgenc`/`bpgdec` STE forward.
- `eval_kodak_and_complexity.py`: Kodak 24-image HVS RD evaluation + CUDA-synchronized A100 latency/VRAM/GMACs profiling.
- `run_all_det_experiments.py`: End-to-end phase orchestrator.
