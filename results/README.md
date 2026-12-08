# Results (phase 2: DINOv2 + LoRA, CAR-LoRA)

Experimental outputs produced by `notebooks/CARLoRA_FINAL_v3.ipynb`, copied from the project's Google Drive folder `CARLoRA/carlora_runs/`. Every number in the paper comes from these files. Model weights (`best_trainable.pt`), the linear-probe model (`linear_probe.joblib`) and the cached DINOv2 features (`feats_*.npz`) are not included.

Phase-1 CNN outputs are in `cnn_baseline/outputs/`.

## Summary tables (`paper_assets/`)

| File | Content |
|---|---|
| `RESULTS.md` | all tables of the paper in one file |
| `results_all_runs.csv` | test metrics per run: macro-F1, balanced accuracy, AUROC, ECE before/after temperature scaling, per-class recall |
| `results_by_method.csv` | the same, mean ± std over seeds per method |
| `paired_bootstrap.csv` | paired comparisons (ΔF1 with 95 % interval, grouped bootstrap by lesion) |
| `robustness_all.csv`, `robustness_summary.csv` | macro-F1 under 6 corruptions × 5 severities, and relative F1 summary (1,352 test images) |
| `xai_vit_summary.csv` | Grad-CAM metrics for the ViT: pointing game, outside-lesion mass, deletion/insertion AUC |
| `protocol_frozen.json` | evaluation protocol frozen before reading the test set, with the amendment for the runs added later |
| `lambda_selection.json` | choice of λ on the validation set |
| `env_versions.json`, `benchmark.json` | library versions; training cost per variant (images per second, minutes per epoch, peak GPU memory) |
| `fig_*.png` | figures (F1 per method, recall per class, calibration, robustness) |

## Per-run files

| Folder | Content |
|---|---|
| `vit_runs/<run>/` | `config.json` (hyper-parameters), `history.csv` (training curves), `val_logits.npy`, `DONE.json` |
| `final_eval/<run>/` | `metrics.json` (test metrics with bootstrap intervals), `confusion_matrix.png`, `test_logits.npy` |
| `final_eval/linear_probe/`, `linear_probe/` | frozen DINOv2 + logistic regression baseline |
| `robustness/<run>.csv` | robustness on the full test set; `*_subset271.csv` are the earlier runs on a 271-image subset, kept for traceability |
| `xai_vit/<run>/` | Grad-CAM `per_sample.csv`, `sanity.csv` (cascading randomisation test), `examples.png` |
| `cnn_fixed/efficientnet_b0_wce_s2/` | re-evaluation of the phase-1 run whose stored logits did not match its checkpoint (corrected test macro-F1 0.669) |

Runs: `lora_ce_s{0,1,2}`, `lora_cb_s0`, `lora_cons_s0_lam5`, `car_s0_lam5`, `car_w_s{0,1,2}_lam5`, `car_w_s0_lam1` (λ selection).

## Other files

- `protocol_frozen_v1.json`: the protocol exactly as first frozen, before the amendment.
- `pip_freeze.txt`: full Colab environment of the final run.

## Notes

- The `examples.png` figures show 8 HAM10000 test images with Grad-CAM overlays. HAM10000: Tschandl P., Rosendahl C., Kittler H., *Scientific Data* 5, 180161 (2018), ISIC Archive, licensed CC BY-NC 4.0 (non-commercial use only).
- `cnn_fixed/.../metrics.json` records the Colab path where the run was stored (`/content/drive/MyDrive/...`); it is not needed to reproduce anything.
