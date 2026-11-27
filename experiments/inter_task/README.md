# T-SCOPE Inter-Task Transfer Experiments (`Det -> Cls`, `Seg`, `Pose`)

Reproducible scripts for comparing **T-SCOPE** (6.11M-param `TemporalSCOPE`) against **Lu et al. (IEEE TCSVT 2024, Table IV & Fig. 7d–i)** under 100% real Bellard BPG (`bpgenc`/`bpgdec`, x265, `m=8`, 4:2:0, 8-bit, `QP ∈ {44, 41, 37, 34, 31, 28}`) and pure FP32+TF32 precision on NVIDIA A100-SXM4-40GB.

## Scripts
- `inter_task_utils.py`: Real Bellard `bpgenc`/`bpgdec` wrappers (bit-exact PPM decode), strict `TemporalSCOPE` loader & FP32 single-image preprocessing (reflect-pad to multiple of 16, exact crop back), and JCTVC-E137 PCHIP + VCEG-M33 Poly3 BD-Rate / BD-Metric calculators.
- `eval_det_to_cls.py`: Inter-task `Det -> Cls` evaluation of `tscope_det_bpg_ft.pt` on ImageNet-1k val (10,000 imgs, 10/class, 1,000 classes, seed=42) with TorchVision `ResNet50` (primary, Table IV & Fig. 7d) + `Swin-T` & `ViT-B/16` (cross-backbone transfer).
- `eval_voc_seg.py`: Semantic Segmentation evaluation on Pascal VOC 2012 val (1,449 images, 21 classes, mIoU 0–100) across `BPG Anchor`, `T-SCOPE Zero-Shot`, `T-SCOPE-Det -> Seg` (Fig. 7e), and `T-SCOPE-Cls -> Seg` (Fig. 7h) sharing identical BPG-compressed images across:
  - `DeepLabv3-ResNet50` (`torchvision.models.segmentation.deeplabv3_resnet50(weights=DEFAULT)`, clean VOC val mIoU = 77.826%)
  - `PSPNet-ResNet50-d8` (OpenMMLab MMSegmentation `pspnet_r50-d8_512x512_20k_voc12aug_20200617_101958-ed5dfbd9.pth`, strict pure-PyTorch `ResNetV1c-50 d8 + PSPHead`, clean VOC val mIoU = 76.798%)
- `eval_coco_pose.py`: Pose Estimation evaluation on COCO 2017 val Keypoints (2,346 person-keypoint images, 6,352 person instances, official `pycocotools.cocoeval.COCOeval(..., 'keypoints')` AP 0–1) across all 4 variants sharing identical BPG-compressed images across:
  - `DeepPose-ResNet50` (OpenMMLab MMPose `deeppose_res50_coco_256x192-f6de6c0e_20210205.pth`, SmoothL1 34-d FC head, clean AP = 0.49740)
  - `DeepPose-ResNet50-RLE` (OpenMMLab MMPose `deeppose_res50_coco_256x192_rle-2ea9bb4a_20220616.pth`, RLE 68-d FC head, clean AP = 0.71315)
- `aggregate_inter_task.py`: Aggregates all raw per-variant JSONs (plus classification's identical BPG anchor/zeroshot/cls_ft JSONs) into unified `inter_task_summary.json`.

## Transparent Dataset Notes
- Lu et al. (IEEE TCSVT 2024) did not specify the semantic segmentation or pose estimation evaluation datasets/splits in the PDF; standard **Pascal VOC 2012 val** (1,449 images, 21 classes) and **COCO 2017 val Keypoints** (`person_keypoints_val2017.json`, 2,346 keypoint-annotated person images, 6,352 person instances) are used and explicitly documented in all output JSON metadata.
