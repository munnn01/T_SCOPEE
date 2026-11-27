# Image Classification Experiments (T-SCOPE vs. Lu et al., IEEE TCSVT 2024)

Self-contained scripts for evaluating and fine-tuning **T-SCOPE** (`TemporalSCOPE`, 6.11M params, `T=1` single-frame mode) against **Lu et al. (IEEE TCSVT 2024)** on **ImageNet ILSVRC2012** across **real Bellard BPG (`bpgenc`/`bpgdec`)** and **real Fraunhofer VVC (`vvencapp`/`vvdecapp`)**.

## Files
- `codec_utils.py`: Parallel `/dev/shm` wrappers for real Bellard `bpgenc`/`bpgdec` (4:2:0, 8-bit, x265) and Fraunhofer `vvencapp`/`vvdecapp` (v1.12.1/v2.3.0, `--preset faster`, `--qpa 0`, `--internal-bitdepth 8`), calibrated YCbCr-4:2:0 8x8 DCT/entropy proxy (`DifferentiableBPGProxy`, Pearson `r=0.973–0.994` vs real `bpgenc`), `HybridBPGSTE`, PCHIP/Poly3 BD-Rate utilities, and `TemporalSCOPE` single-frame inference helper.
- `setup_and_prepare.py`: Builds `libbpg` and `vvenc`/`vvdec`, acquires real 1,000-class ImageNet ILSVRC2012, builds strictly disjoint train/eval manifests, and runs 200-image clean accuracy + codec calibration checks.
- `eval_classification.py`: Evaluates Codec Anchor, T-SCOPE v3 Zero-Shot (`tscope_soup_full_tscope.pt`), and T-SCOPE-Cls (FT) (`tscope_cls_bpg_ft.pt`) across `ResNet50`, `Swin-T`, `ViT-B/16` (BPG, `QP ∈ {44, 41, 37, 34, 31, 28}`) and `ResNet50`, `ResNeSt50` (`resnest50d`, VVC, `QP ∈ {43, 40, 37, 32, 28}`).
- `train_tscope_cls.py`: Two-phase fine-tuning of `TemporalSCOPE` (`strict=True` `state_dict` preserved) with frozen `ResNet50` teacher (KL + CE + spatial `layer3`/`layer4` feature consistency + relative bitrate + MSE fidelity), real `bpgenc`/`bpgdec` STE forward, strict zero-leakage dev500 real-BPG validation, and EMA checkpointing.
- `aggregate_results.py`: Aggregates per-variant JSONs into structured benchmark summaries with PCHIP & VCEG-M33 Poly3 BD-Rate (%) and BD-Top1 (%) alongside exact Lu et al. (2024) references.
