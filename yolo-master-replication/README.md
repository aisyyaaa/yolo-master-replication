# YOLO-Master Replication: COCO & Brain Tumor MRI

Replication study of **YOLO-Master: MOE-Accelerated with Specialized Transformers for Enhanced Real-time Detection** (Lin, Peng, Gan, Zhu & Liu, **CVPR 2026**), extended to brain tumor detection in MRI, with an interactive demo app.

- 📄 Paper: [CVPR 2026 Open Access](https://openaccess.thecvf.com/content/CVPR2026/html/Lin_YOLO-Master_MOE-Accelerated_with_Specialized_Transformers_for_Enhanced_Real-time_Detection_CVPR_2026_paper.html)
- 🔗 Official code & weights: [Tencent/YOLO-Master](https://github.com/Tencent/YOLO-Master)

YOLO-Master uses a Mixture-of-Experts (MoE) design so that each image is routed through specialized computation paths. This project tests the paper's three main claims with the official code and weights, then checks how the model behaves on a very different domain: brain MRI.

---

## Summary

| Claim | Result |
|---|---|
| 1. Higher accuracy than other nano detectors (COCO) | ✅ **Replicated**: 43.1 mAP vs 42.4 reported; all baselines match the paper within ±0.1 |
| 2. Largest gains in dense scenes | ✅ **Replicated**: +2.9 mAP over YOLO11n on sparse images → +4.3 on scenes with >10 objects |
| 3. Adaptive computation while staying as fast as standard YOLO | ❌ **Not observed**: 2.2× slower than YOLO11n on T4/PyTorch (paper: 1.08× with TensorRT); latency does not depend on scene complexity |
| Repo: LoRA rank 4 is best for simple datasets (Brain Tumor) | ✅ **Replicated**: r=4 best; LoRA (~5% trainable params) reaches 98.5% of full fine-tuning |
| Repo: Brain Tumor LoRA reaches 0.52 mAP50 / 0.39 mAP50-95 | ⚠️ **Not reproduced**: replication reached 0.977 / 0.724 (repo configuration not fully documented) |

---

## 1. COCO replication (`notebooks/01_replikasi_coco_yolo_master.ipynb`)

Official pretrained weights evaluated on all **5,000 COCO val2017 images** with the official COCO evaluator (pycocotools). Training from scratch (600 epochs, multi-GPU) was out of scope.

| Model | Params (M) | Paper mAP50-95 | Replicated mAP50-95 | Paper mAP50 | Replicated mAP50 | Latency T4 FP16, batch 1 (ms) |
|---|---|---|---|---|---|---|
| YOLO-Master-EsMoE-N | 2.69 | 42.4 | **42.8** | 59.2 | **59.3** | 25.97 |
| YOLO-Master-v0.1-N | 7.55 | 42.4 | **43.1** | 59.2 | **59.7** | 25.08 |
| YOLOv10n | 2.78 | 38.5 | 38.5 | 53.8 | 53.7 | 12.07 |
| YOLO11n | 2.62 | 39.4 | 39.4 | 55.3 | 55.3 | 11.22 |
| YOLO12n | 2.60 | 40.6 | 40.6 | 56.7 | 56.6 | 16.98 |

The repository released two N-size weights and does not state which one matches the paper, so both were evaluated. Both match the values reported in the repository README (42.7 and 42.9) within ±0.2. YOLOv13-N from the paper's table was not evaluated because its weights are not available in Ultralytics.

**Dense-scene analysis** (mAP50-95 by objects per image):

| Group | Images | YOLO-Master-v0.1-N | YOLO11n | Δ |
|---|---|---|---|---|
| Sparse (1–3 objects) | 2,062 | 60.1 | 57.2 | +2.9 |
| Medium (4–10) | 1,692 | 46.4 | 42.3 | +4.1 |
| Dense (>10) | 1,198 | 35.1 | 30.9 | **+4.3** |

**Adaptive computation:** Spearman correlation between per-image latency and object count is ≈ 0 for every model (−0.07 to 0.04), so no adaptive compute was observed with PyTorch inference.

**By object size:** YOLO-Master-v0.1-N improves over YOLO11n on small (+3.0), medium (+4.9) and large (+3.3) objects.

<p align="center"><img src="results/coco/replikasi_vs_paper.png" width="90%"></p>
<p align="center"><img src="results/coco/map_per_kepadatan.png" width="70%"></p>

## 2. Brain tumor MRI

Dataset: Ultralytics Brain Tumor Detection dataset (994 train / 121 validation images in the downloaded version, 123 tumor boxes in validation).

> 🔎 **Data note:** every tumor box in this version of the dataset is labeled class 0, named `negative`; class `positive` is never used. The task is therefore effectively single-class tumor detection, and the demo app displays the class as `tumor`.

### 2a. Baseline comparison (`notebooks/02_mri_baseline_tiga_model.ipynb`)

Full fine-tuning, 50 epochs, identical settings:

| Model | Params | Precision | Recall | mAP50 | mAP50-95 | Inference |
|---|---|---|---|---|---|---|
| YOLO-Master-N | 7.52M | 0.941 | **0.951** | 0.975 | 0.735 | 11.2 ms |
| YOLO11n | 2.59M | 0.968 | 0.935 | 0.980 | 0.749 | 5.3 ms |
| YOLO11s | 9.43M | **0.981** | 0.935 | **0.987** | **0.750** | 12.1 ms |

Differences in mAP (≤0.015) are within the noise of a 123-object validation set. YOLO-Master's dense-scene advantage has little room to help here, since MRI has about one tumor per image.

### 2b. LoRA replication & improvement (`notebooks/03_mri_replikasi_lora_dan_peningkatan.ipynb`)

**Replication** of the repository's *Downstream Scenario LoRA Matrix Test Report* (Brain Tumor), using YOLO-Master-N:

| LoRA rank | Repo mAP50 | Replicated mAP50 | Repo mAP50-95 | Replicated mAP50-95 |
|---|---|---|---|---|
| 4 | 0.5232 | **0.9765** | 0.3863 | **0.7239** |
| 8 | 0.5133 | 0.9651 | 0.3692 | 0.7085 |
| 16 | 0.4989 | 0.9698 | 0.3744 | 0.7134 |

The repo's base model and epoch count are not documented; this replication used 15 planned epochs (13 completed within the time cap). Peak VRAM was ~9.5 GB vs ~1.0 GB reported.

**Improvement attempt:** MRI-specific recipe (no hue/saturation augmentation for grayscale scans, small rotations, cosine LR, longer training), a larger model (EsMoE-S) and test-time augmentation.

| Experiment | Epochs | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| Baseline: full fine-tune, default | 50 | 0.975 | **0.735** | 0.941 | **0.951** |
| MRI recipe, full 80 epochs | 80 | **0.987** | 0.726 | **0.974** | 0.922 |
| MRI recipe (stopped by time cap) | 48 | 0.987 | 0.711 | 0.966 | 0.935 |
| MRI recipe + TTA | 48 | 0.985 | 0.693 | 0.959 | 0.959 |
| EsMoE-S + MRI recipe (stopped by time cap) | 18 | 0.951 | 0.670 | 0.931 | 0.884 |

The MRI recipe raised mAP50 and precision but lowered recall, with mAP50-95 unchanged within noise. For screening, where a missed tumor costs more than a false alarm, the default model remains the better choice. TTA did not help.

<p align="center"><img src="results/mri/replikasi_lora_vs_repo.png" width="80%"></p>

## 3. Demo app (`demo/app.py`, `notebooks/04_demo_app_gradio.ipynb`)

A Gradio web app with three tabs:
- **Image:** YOLO-Master-N vs YOLO11n side by side, with object counts and inference time
- **Video:** side-by-side video with per-frame object count and latency
- **Brain Tumor MRI:** tumor detection with the fine-tuned model

**Run on Colab/Kaggle:** open `04_demo_app_gradio.ipynb` with a T4 GPU and run all cells. The last cell prints a public `gradio.live` link. If no MRI weights are provided, the notebook retrains the MRI model (~45–60 min).

**Run locally:**
```bash
git clone --depth 1 https://github.com/Tencent/YOLO-Master.git
pip install -e YOLO-Master
pip install -r requirements.txt
cd demo
python app.py            # open http://127.0.0.1:7860
```
The fine-tuned MRI model (`demo/mri_best.pt`, 15.6 MB; mAP50 0.985, mAP50-95 0.738, recall 0.951) and example images are included. `YOLO-Master-v0.1-N.pt` and `yolo11n.pt` are downloaded automatically on first run. Works on CPU or Apple MPS, only slower.

---

## How to reproduce

| Notebook | What it does | Runtime (T4) |
|---|---|---|
| `01_replikasi_coco_yolo_master.ipynb` | COCO val2017 evaluation, dense-scene and latency analyses | ~45–75 min |
| `02_mri_baseline_tiga_model.ipynb` | MRI fine-tuning of YOLO-Master-N, YOLO11n, YOLO11s | ~2 h |
| `03_mri_replikasi_lora_dan_peningkatan.ipynb` | LoRA replication + improvement attempts | ~2–3.5 h |
| `04_demo_app_gradio.ipynb` | Builds and launches the demo app | 5 min (with weights) / ~1 h (retrain) |

All notebooks run on Kaggle or Google Colab with a T4 GPU and internet access. They install YOLO-Master's Ultralytics fork, which replaces the standard `ultralytics` package. Run them interactively rather than as a Kaggle commit: the demo cell keeps running, and long commits may stall while saving output.

## Limitations

- COCO: evaluation only (no retraining); latency measured with PyTorch on a T4, not TensorRT as in the paper.
- MRI: small validation set (121 images, 123 objects) and a single seed, so small differences are not significant.
- The repo's Brain Tumor LoRA configuration is not fully documented, so its absolute numbers could not be matched.
- Improvement experiments changed several settings at once; their individual contributions were not isolated.
- **The MRI model is an educational demo, not a diagnostic tool.**

## Next steps

- Export to TensorRT to test the speed claim on equal terms
- Multi-seed / cross-validation runs for the MRI experiments
- Ablation of each part of the MRI recipe

## References

- Lin, X., Peng, J., Gan, Z., Zhu, J., & Liu, J. (2026). *YOLO-Master: MOE-Accelerated with Specialized Transformers for Enhanced Real-time Detection*. CVPR 2026.
- Lin, T.-Y., et al. (2014). *Microsoft COCO: Common Objects in Context*. ECCV 2014.
- Ultralytics. *Brain Tumor Detection Dataset*. https://docs.ultralytics.com/datasets/detect/brain-tumor/

## Author

Mutiara Aisyah Salsabila, Informatics, Universitas Diponegoro · [GitHub @aisyyaaa](https://github.com/aisyyaaa)

YOLO-Master and its Ultralytics fork are licensed under AGPL-3.0; this project uses them unmodified.
