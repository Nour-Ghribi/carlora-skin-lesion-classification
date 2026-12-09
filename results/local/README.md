# Extra seeds and external validation (local runs, December 2026)

Two experiments added after the main study, run on a laptop RTX 4060 (8 GB) with
`scripts/run_overnight.py`. Same split, model, losses and hyperparameters as
`notebooks/CARLoRA_FINAL_v3.ipynb`. No weights or images are stored here.

## 1. Three seeds for every variant (HAM10000 test, 1,352 images)

Seeds 1 and 2 were trained for the three variants that had a single seed
(`lora_cb`, `lora_cons`, `car`, λ = 5). The Colab runs (seed 0 of every variant, and
seeds 1-2 of `lora_ce` and `car_w`) were re-evaluated on the same machine, so every
number below comes from the same evaluation code and GPU.

| Method | Test macro-F1 (mean ± sd, 3 seeds) | Balanced accuracy | Melanoma sensitivity |
|---|---|---|---|
| CAR-LoRA (uniform) | **0.756 ± 0.015** | 0.751 ± 0.019 | 0.646 ± 0.028 |
| CAR-LoRA (weighted) | 0.748 ± 0.019 | **0.753 ± 0.028** | 0.644 ± 0.054 |
| LoRA + class-balanced CE | 0.748 ± 0.027 | 0.752 ± 0.018 | 0.674 ± 0.069 |
| LoRA + consistency | 0.738 ± 0.013 | 0.715 ± 0.015 | 0.607 ± 0.048 |
| LoRA + CE | 0.716 ± 0.007 | 0.704 ± 0.004 | 0.570 ± 0.113 |

**Reading.** Class-balanced cross-entropy accounts for most of the gain over plain
LoRA (+0.03 macro-F1). Adding the consistency term on top of it changes macro-F1 by
at most +0.008, well inside the seed-to-seed spread. The consistency term alone (with
plain CE) gives +0.02. The earlier single-seed values of `lora_cb` (0.708) and
`car` (0.745) were at the low end of their 3-seed range.

Reproducibility check: `car_w_s0_lam5` evaluated here gives the same prediction as
on Colab for 99.8% of the validation images (validation macro-F1 0.788 here, 0.792 on
Colab; the GPUs use different reduced precision, bf16 here and fp16 on the T4).
For the three single-seed runs published in the main README, the re-evaluated test
macro-F1 differs from the Colab value by at most 0.009 (`lora_cb_s0`: 0.717 vs 0.708).

Files: `ham10000_test_all_runs.csv`, `ham10000_test_by_method.csv`, `runs/` (configs and
training curves of the new runs), `repro_check_car_w_s0_lam5.json`.

## 2. External validation on BCN20000

[BCN20000](https://api.isic-archive.com/collections/249/) (Hospital Clínic de
Barcelona, dermoscopic, CC-BY-NC), downloaded from the ISIC Archive with
`scripts/download_isic.py`, evaluated with `scripts/external_eval.py`. No model was
trained or tuned on it.

- Diagnoses mapped to the HAM10000 classes before any model was run: nevus → nv,
  melanoma → mel, BCC → bcc, seborrheic keratosis / solar lentigo / lichen-planus-like
  keratosis → bkl, actinic keratosis → akiec, dermatofibroma → df.
- Excluded: melanoma metastasis (629), invasive squamous cell carcinoma (558) and scar
  (314), which have no HAM10000 class; 64 images that are perceptual near-duplicates of a
  HAM10000 image (Hamming ≤ 4, the phase-1 rule).
- Evaluated: **16,076 images** (nv 5,600, mel 3,997, bcc 3,672, bkl 1,551, akiec 1,088,
  df 168; no vascular lesions). Macro-F1 and balanced accuracy over these 6 classes;
  95% intervals by bootstrap over lesions.

| Method | Macro-F1 | Balanced acc. | Melanoma AUROC | Mel. sensitivity at 90% specificity | Runs |
|---|---|---|---|---|---|
| CAR-LoRA (weighted) | **0.438 ± 0.005** | **0.493 ± 0.017** | 0.826 ± 0.011 | 0.555 ± 0.021 | 3 |
| CAR-LoRA (uniform) | 0.435 ± 0.003 | 0.488 ± 0.012 | 0.826 ± 0.011 | 0.565 ± 0.022 | 3 |
| LoRA + class-balanced CE | 0.430 ± 0.007 | 0.486 ± 0.011 | 0.823 ± 0.005 | 0.543 ± 0.017 | 3 |
| LoRA + consistency | 0.413 ± 0.004 | 0.458 ± 0.014 | 0.826 ± 0.005 | 0.572 ± 0.017 | 3 |
| LoRA + CE | 0.411 ± 0.009 | 0.449 ± 0.019 | 0.822 ± 0.006 | 0.556 ± 0.018 | 3 |
| EfficientNet-B0 (reference CNN) | 0.341 | 0.371 | 0.709 | 0.346 | 1 |

Paired bootstrap on the same images (seed 0): CAR-LoRA (weighted) − LoRA + CE =
+0.014 [0.004, 0.024]; CAR-LoRA (weighted) − CNN = +0.095 [0.080, 0.109];
LoRA + CE − CNN = +0.081 [0.066, 0.095].

**Reading.**
- Every model loses a lot on a new hospital: macro-F1 falls from about 0.75 to about
  0.43. HAM10000 test scores overestimate performance elsewhere.
- DINOv2 + LoRA keeps a clear lead over the CNN (+0.08 to +0.10 macro-F1, melanoma AUROC
  0.82-0.83 vs 0.71), and the lead is larger than on HAM10000.
- The class-balanced variants (CAR-LoRA, LoRA-CB) generalize better than the CE
  variants (0.43-0.44 vs 0.41), consistently over seeds.
- Weakest classes: actinic keratosis (recall about 0.15) and BCC (about 0.42); many of
  them are predicted as benign keratosis.

Files: `bcn20000_external_all_runs.csv`, `bcn20000_external_by_method.csv`,
`bcn20000_paired_bootstrap.csv`, `bcn20000_summary.json`.

## Reproduce

```bash
pip install -r requirements.txt   # with a CUDA build of PyTorch
python scripts/download_isic.py --collection 249 --out ../external/bcn20000
# trained Colab weights in ../carlora_local_runs/drive/vit_runs/<run>/best_trainable.pt
# and the reference CNN in ../carlora_local_runs/drive/ckpt/best.pt
python scripts/run_overnight.py
python scripts/summarize_local.py
```

Training pauses when the GPU reaches 83 °C and resumes at 70 °C (`CARLORA_MAX_TEMP`,
`CARLORA_RESUME_TEMP`); on the laptop used, each consistency run took about one hour.
