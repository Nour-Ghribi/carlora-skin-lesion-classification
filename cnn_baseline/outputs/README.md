# Phase 1 outputs (Maram Laouini)

Results of the 11 CNN runs exactly as produced by the phase-1 pipeline (`cnn_baseline/`), without model weights (`best.pt` files are kept on Google Drive).

| File | Content |
|---|---|
| `skin-xai-runs/splits.csv` | leakage-free split used by every result of the project (SHA-256 `0a0c8fcd…c131`): image and lesion ids, label, MD5, perceptual hash, group, subset. No images. |
| `skin-xai-runs/<run>/metrics.json` | test metrics: macro-F1, balanced accuracy, sensitivity and specificity per class, AUROC, calibration, bootstrap intervals |
| `skin-xai-runs/<run>/history.csv` | training curves (loss, validation macro-F1 per epoch) |
| `skin-xai-runs/<run>/config.json`, `temperature.json` | run configuration and temperature-scaling value |
| `skin-xai-runs/<run>/val_logits.npy`, `test_logits.npy` | model outputs used for the paired comparisons |
| `skin-xai-runs/cnn_params.json` | trainable parameters per model |
| `skin-xai-runs/results.md` | summary table of all runs (mean ± std over seeds), as written by phase 1 |
| `skin-xai-runs/comparaison_robustesse.csv`, `comparaison_explicabilite.csv` | cross-run robustness and explainability comparisons |
| `skin-xai-runs/<run>/confusion_matrix.png`, `reliability.png` | test confusion matrix and calibration curve before/after temperature scaling |
| `skin-xai-runs/<run>/subgroups.csv` | test metrics by subgroup (sex, age band, body site, diagnosis method) — 7 runs |
| `skin-xai-runs/<run>/robustness_perturb.csv`, `.png` | macro-F1 and melanoma sensitivity under blur, noise, JPEG, brightness, contrast, occlusion — 5 runs |
| `skin-xai-runs/<run>/explain_gradcam/` | Grad-CAM evaluation: `summary.csv` (pointing game, deletion/insertion, outside-lesion mass), `per_sample.csv`, `sanity.csv` (randomisation test), `examples.png` |
| `skin-xai-runs/efficientnet_b0_wce_s0/explain_gradcampp/` | same evaluation with Grad-CAM++ |

Runs: `baseline_ce_s0`, `resnet50_ce_s0`, `efficientnet_b0_{ce,wce}_s{0,1,2}`, `efficientnet_b0_{focal,ls,sampler}_s0`.

**Image attribution.** The `examples.png` figures show 12 HAM10000 test images with Grad-CAM overlays and Otsu lesion masks. HAM10000: Tschandl P., Rosendahl C., Kittler H., *Scientific Data* 5, 180161 (2018), ISIC Archive, licensed CC BY-NC 4.0 — non-commercial use only. No other dataset images are included in this repository.

**Audit note (phase 2).** For `efficientnet_b0_wce_s2`, the stored logits did not match the final checkpoint. The run was re-evaluated from its checkpoint by `notebooks/CARLoRA_FINAL_v3.ipynb`; the corrected test macro-F1 is 0.669, and this corrected value is the one reported in the README and the paper. The files here are left unchanged, so `results.md` still shows the pre-audit WCE mean (0.585 ± 0.108).
