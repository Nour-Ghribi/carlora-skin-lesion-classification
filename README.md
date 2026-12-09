# carlora-skin-lesion-classification

## CAR-LoRA: Consistency-Regularized LoRA of DINOv2 for Skin Lesion Classification

IDS5 — Computer Vision and Deep Learning project, Topic 6 (skin lesion classification with explainable AI).
Faculté des Sciences de Tunis, Université de Tunis El Manar.

**Authors:** Nour Ghribi, Maram Laouini, Mariem Bouchadakh

> **Research prototype only.** Nothing in this repository is a medical device. Do not use it to diagnose, treat or rule out any condition.

![CAR-LoRA demo: dermatoscope-style lens with the attention map, and the 7 class scores](docs/demo_attention.png)

*Demo interface. In this preview the model was loaded without its trained weights, so all 7 scores are equal (14.3%); with the trained weights the scores and the attention map are the model's real output.*

**Demo video (French narration, 1 min 24):** [`docs/demo_fr.mp4`](docs/demo_fr.mp4), recorded with the trained weights on two public-domain images. See [Run the demo](#run-the-demo).

## Summary

We classify 7 types of dermoscopic lesions on HAM10000 under a **lesion-disjoint, leakage-free split** and a **protocol frozen on validation before the test set was read**. A frozen DINOv2 ViT-S/14 is adapted with LoRA (223,879 trainable parameters). **CAR-LoRA** adds a class-balanced cross-entropy and a Jensen–Shannon consistency term between two augmented views.

| Method | Seeds | Test macro-F1 | Balanced acc. | Trainable parameters |
|---|---|---|---|---|
| **CAR-LoRA (weighted)** | 3 | **0.747 ± 0.020** | **0.752 ± 0.030** | 223,879 |
| CAR-LoRA (uniform) | 1 | 0.745 | 0.739 | 223,879 |
| LoRA + consistency | 1 | 0.739 | 0.710 | 223,879 |
| LoRA + CE | 3 | 0.715 ± 0.009 | 0.703 ± 0.005 | 223,879 |
| LoRA + class-balanced CE | 1 | 0.708 | 0.727 | 223,879 |
| EfficientNet-B0 WCE (best CNN) | 3 | 0.654 ± 0.019 | 0.681 ± 0.020 | 4,016,515 |
| DINOv2 linear probe | 1 | 0.546 | 0.537 | 2,695 |

- Every LoRA variant beats the validation-selected CNN reference significantly (paired bootstrap, +0.09 to +0.12 macro-F1).
- CAR-LoRA vs. plain LoRA: +0.03 macro-F1, consistent over 3 seeds but not significant on a single seed.
- CAR-LoRA keeps the largest share of its F1 under 6 corruption families, with the largest margin on unseen corruptions (noise, JPEG).
- Grad-CAM maps hit the lesion about twice as often as chance and pass a cascading randomization sanity check.
- **Follow-up (3 seeds for every variant, external test on BCN20000):** most of the gain over plain LoRA comes from the class-balanced loss; the consistency term adds at most +0.008 on top, within seed noise. On 16,076 BCN20000 images from another hospital, every model drops to about 0.43 macro-F1, but DINOv2 + LoRA keeps a clear lead over the CNN (+0.095 [0.080, 0.109], melanoma AUROC 0.83 vs 0.71). Details: [`results/local/`](results/local/).

Full results, ablation, robustness and explainability: [`results/`](results/).

## Project phases

| Phase | Content | Where |
|---|---|---|
| 1. CNN study (Maram Laouini) | Duplicate detection and leakage-free split, EDA, CNN baselines (small CNN, ResNet-50, EfficientNet-B0 with CE, WCE, focal, label smoothing, sampler; 3 seeds for CE and WCE), calibration, robustness, Grad-CAM evaluation, first Gradio prototype | [`cnn_baseline/`](cnn_baseline/) |
| 2. Audit, DINOv2 + LoRA, CAR-LoRA (Nour Ghribi, Mariem Bouchadakh) | Audit of the 11 CNN runs (one stale checkpoint corrected), linear probe, LoRA variants, CAR-LoRA, frozen protocol, final evaluation, robustness and XAI on the transformers, final demo | [`notebooks/`](notebooks/), [`demo/`](demo/) |

Phase 2 reuses the phase-1 split, augmentations, corruption families and XAI protocol unchanged, so that CNN and transformer results are directly comparable.

## Repository layout

```
cnn_baseline/                      phase 1: CNN pipeline (src/, run_all.sh, notebook, first Gradio app)
cnn_baseline/outputs/              phase 1: results of the 11 CNN runs (metrics, curves, logits, split)
notebooks/CARLoRA_FINAL_v3.ipynb   phase 2: full pipeline (checks, training, evaluation, robustness, XAI, tables)
notebooks/history/                 earlier version of the phase-2 notebook (overnight GPU run)
demo/server.py                     demo backend (FastAPI): model, calibrated scores, Grad-CAM
demo/web/                          demo interface (React, no build step)
demo/CARLoRA_demo_colab.ipynb      launches the demo on Colab
results/                           result tables and figures exported by the notebook
results/local/                     follow-up: 3 seeds per variant and external validation on BCN20000
scripts/                           local (non-Colab) training, evaluation and external validation
requirements.txt
```

## Reproduce the results

The pipeline runs on Google Colab with a free T4 GPU.

1. Put the phase-1 CNN runs (`skin-xai-runs-light.zip`) in `MyDrive/CARLoRA/`. The notebook reads them but never modifies them. To retrain the CNNs from scratch instead, follow `cnn_baseline/README.md` (`run_all.sh`).
2. Open `notebooks/CARLoRA_FINAL_v3.ipynb` in Colab (from your own Drive, not from a shared folder, otherwise "Run all" is disabled).
3. Runtime → Change runtime type → **T4 GPU** → Save. If a CPU session was already running, use Runtime → Disconnect and delete runtime so the GPU is applied.
4. Runtime → **Run all**, and allow Drive access. Check that the first outputs show `Nouveaux entraînements : OUI` and `gpu: Tesla T4`.
5. Outputs are written to `MyDrive/CARLoRA/carlora_runs/`. After a disconnection, run all again: finished runs (`DONE.json`) are skipped and an interrupted run resumes from its last epoch (`last.pt`).

Data: HAM10000 is downloaded anonymously from Kaggle (`kmader/skin-cancer-mnist-ham10000`) with `kagglehub`. Images are **not** redistributed in this repository. Every image is checked by MD5, and the split file by SHA-256 (`0a0c8fcdc7628b85681415011172f22b0d36c8df56b9a34314a158346457c131`).

Duration on a T4: about 115 s per epoch without consistency and 195 s with it; the full pipeline (11 runs + evaluation) takes about 6 to 7 hours of GPU time.

### Protocol

- Lesion-disjoint split (7,175 / 1,488 / 1,352), with near-duplicates grouped by perceptual hash; 0 overlap verified.
- λ ∈ {1, 5} selected on validation (λ = 5); early stopping on validation macro-F1.
- `protocol_frozen.json` records runs, validation scores and validation-logit fingerprints before any test evaluation. Runs planned before the freeze but finished after it were added through a recorded amendment (`protocol_frozen_v1.json` keeps the original).
- 95% confidence intervals by bootstrap over lesion groups (1,000 resamples); paired bootstrap for comparisons.

### Environment

Python 3.13, PyTorch 2.14.1, timm 1.0.31, peft 0.22.0, scikit-learn 1.6.1, numpy 2.4.6. Exact versions of every run are saved in `env_versions.json` and `pip_freeze.txt`.

## Run the demo

The demo is a web interface (React) served by a small FastAPI backend that runs the real CAR-LoRA model (`car_w_s0_lam5`): upload a dermoscopic image, read the calibrated scores of the 7 classes, and switch to the attention map (Grad-CAM) with an adjustable overlay. A permanent notice states that it is not a medical device.

**Video:** [`docs/demo_fr.mp4`](docs/demo_fr.mp4) (1 min 24, French narration with subtitles) shows the demo with the trained weights and a temperature of 1.149. The model reads a melanoma at 0.96 with the attention map on the lesion, then a seborrheic keratosis that it classifies correctly but with low confidence (0.51, nevus at 0.26). The narration is synthesized offline with Piper (voice fr_FR-upmc-medium, speaker Jessica). The two images come from the ISIC Archive and are in the public domain (CC-0): ISIC_0000031 (invasive melanoma) and ISIC_0001113 (seborrheic keratosis), both confirmed by histopathology. Neither image is part of HAM10000, so the model never saw them.

| Start screen | On a phone |
|---|---|
| ![Start screen of the demo](docs/demo_home.png) | ![Demo on a phone](docs/demo_mobile.png) |

**On Colab (simplest):** open [`demo/CARLoRA_demo_colab.ipynb`](https://colab.research.google.com/github/Nour-Ghribi/carlora-skin-lesion-classification/blob/main/demo/CARLoRA_demo_colab.ipynb), choose a T4 GPU, run all, and open the printed link. The weights are read from `MyDrive/CARLoRA/carlora_runs/vit_runs/car_w_s0_lam5/best_trainable.pt`. An optional cell creates a temporary public link.

**Locally:**

```bash
pip install -r requirements.txt
python demo/server.py --weights path/to/best_trainable.pt --temperature 1.149
# then open http://127.0.0.1:8000
```

The interface (`demo/web/`) has no build step and no external dependency at run time: React, htm and the Instrument Sans/Serif fonts are vendored. Weights are loaded with `weights_only=True`, uploads are limited to 15 MB, and images are not stored.

## Limitations

- Trained on a single dataset; external validation on one other hospital only (BCN20000, no vascular lesions); both datasets are dominated by light skin types.
- Lesion-level split, not patient-level (HAM10000 has no patient identifier).
- Robustness and XAI on one model per method. Seeds 1-2 of three variants were trained on a different GPU (RTX 4060, bf16) than the other runs (T4, fp16).
- Lesion masks for XAI metrics come from Otsu thresholding, not expert segmentation.

## References

Main works used: HAM10000 (Tschandl et al., 2018), DINOv2 (Oquab et al., 2023), ViT registers (Darcet et al., 2024), LoRA (Hu et al., 2022), class-balanced loss (Cui et al., 2019), AugMix (Hendrycks et al., 2020), Grad-CAM (Selvaraju et al., 2017), sanity checks (Adebayo et al., 2018). 
