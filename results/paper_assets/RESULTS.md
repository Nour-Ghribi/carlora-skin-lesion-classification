# Résultats CAR-LoRA (générés automatiquement)

Protocole figé le 2026-12-08 05:04:08, λ* = 5.0, CNN de référence (validation) = efficientnet_b0_sampler_s0.

Runs non terminés (non évalués) : aucun. Matériel : Tesla T4.

## Tous les runs (test, 1 352 images)
| méthode | famille | seed | F1 macro | IC95 bas | IC95 haut | bal. acc. | AUROC macro | ECE après TS | sens. mel | sens. df | sens. vasc | param. entraînables |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| car_w | ViT | 2 | 0.770 | 0.715 | 0.809 | 0.782 | 0.971 | 0.019 | 0.607 | 0.733 | 1.000 | 223879 |
| car | ViT | 0 | 0.745 | 0.676 | 0.792 | 0.739 | 0.972 | 0.016 | 0.614 | 0.533 | 1.000 | 223879 |
| lora_cons | ViT | 0 | 0.739 | 0.663 | 0.790 | 0.710 | 0.971 | 0.010 | 0.607 | 0.467 | 1.000 | 223879 |
| car_w | ViT | 0 | 0.737 | 0.667 | 0.786 | 0.751 | 0.971 | 0.021 | 0.703 | 0.600 | 1.000 | 223879 |
| car_w | ViT | 1 | 0.734 | 0.664 | 0.786 | 0.723 | 0.969 | 0.020 | 0.628 | 0.333 | 1.000 | 223879 |
| lora_ce | ViT | 1 | 0.724 | 0.651 | 0.779 | 0.709 | 0.968 | 0.016 | 0.655 | 0.467 | 1.000 | 223879 |
| lora_ce | ViT | 2 | 0.711 | 0.631 | 0.769 | 0.699 | 0.969 | 0.027 | 0.614 | 0.467 | 1.000 | 223879 |
| lora_cb | ViT | 0 | 0.708 | 0.635 | 0.760 | 0.727 | 0.966 | 0.027 | 0.738 | 0.467 | 1.000 | 223879 |
| lora_ce | ViT | 0 | 0.708 | 0.637 | 0.767 | 0.701 | 0.967 | 0.021 | 0.434 | 0.400 | 1.000 | 223879 |
| efficientnet_b0_wce | CNN | 2 | 0.669 | 0.607 | 0.718 | 0.696 | 0.951 | 0.030 | 0.559 | 0.600 | 0.933 | 4016515 |
| efficientnet_b0_ce | CNN | 1 | 0.661 | 0.595 | 0.723 | 0.664 | 0.953 | 0.023 | 0.476 | 0.400 | 0.933 | 4016515 |
| efficientnet_b0_wce | CNN | 0 | 0.661 | 0.597 | 0.708 | 0.658 | 0.954 | 0.024 | 0.510 | 0.400 | 1.000 | 4016515 |
| efficientnet_b0_ls | CNN | 0 | 0.657 | 0.593 | 0.709 | 0.608 | 0.945 | 0.020 | 0.434 | 0.400 | 0.800 | 4016515 |
| efficientnet_b0_focal | CNN | 0 | 0.639 | 0.581 | 0.697 | 0.616 | 0.951 | 0.019 | 0.469 | 0.200 | 0.933 | 4016515 |
| efficientnet_b0_wce | CNN | 1 | 0.633 | 0.573 | 0.683 | 0.689 | 0.949 | 0.018 | 0.414 | 0.600 | 1.000 | 4016515 |
| efficientnet_b0_sampler | CNN | 0 | 0.621 | 0.556 | 0.682 | 0.633 | 0.947 | 0.040 | 0.600 | 0.333 | 0.800 | 4016515 |
| resnet50_ce | CNN | 0 | 0.617 | 0.543 | 0.678 | 0.597 | 0.949 | 0.024 | 0.434 | 0.333 | 0.933 | 23522375 |
| efficientnet_b0_ce | CNN | 0 | 0.609 | 0.556 | 0.661 | 0.571 | 0.951 | 0.025 | 0.428 | 0.133 | 0.800 | 4016515 |
| efficientnet_b0_ce | CNN | 2 | 0.607 | 0.547 | 0.663 | 0.591 | 0.951 | 0.026 | 0.503 | 0.133 | 0.867 | 4016515 |
| DINOv2 linear probe | ViT gelé | 0 | 0.546 | 0.491 | 0.593 | 0.537 | 0.920 | 0.036 | 0.386 | 0.267 | 0.733 | 2695 |
| baseline_ce | CNN | 0 | 0.386 | 0.330 | 0.439 | 0.344 | 0.898 | 0.019 | 0.269 | 0.000 | 0.467 | 1175015 |

## Comparaisons appariées
| A | B | ΔF1 macro | IC95 bas | IC95 haut | verdict F1 | Δ rappel akiec/df/vasc |
|---|---|---|---|---|---|---|
| car_w_s0_lam5 | lora_ce_s0 | 0.028 | -0.019 | 0.077 | non distinguable | 0.060 |
| lora_cb_s0 | lora_ce_s0 | -0.002 | -0.051 | 0.047 | non distinguable | 0.013 |
| lora_cons_s0_lam5 | lora_ce_s0 | 0.029 | -0.008 | 0.067 | non distinguable | -0.028 |
| car_s0_lam5 | lora_ce_s0 | 0.036 | -0.007 | 0.077 | non distinguable | 0.020 |
| car_w_s0_lam5 | efficientnet_b0_sampler_s0 | 0.116 | 0.067 | 0.171 | A > B | 0.196 |
| lora_cb_s0 | efficientnet_b0_sampler_s0 | 0.086 | 0.038 | 0.143 | A > B | 0.149 |
| lora_ce_s0 | efficientnet_b0_sampler_s0 | 0.088 | 0.033 | 0.145 | A > B | 0.136 |
| lora_cons_s0_lam5 | efficientnet_b0_sampler_s0 | 0.117 | 0.058 | 0.181 | A > B | 0.108 |
| car_s0_lam5 | efficientnet_b0_sampler_s0 | 0.123 | 0.074 | 0.179 | A > B | 0.156 |
| linear_probe | efficientnet_b0_sampler_s0 | -0.075 | -0.136 | -0.012 | A < B | -0.047 |
| car_w_s0_lam5 | car_s0_lam5 | -0.008 | -0.033 | 0.021 | non distinguable | 0.040 |
| car_s0_lam5 | lora_cb_s0 | 0.037 | 0.002 | 0.073 | A > B | 0.007 |
| car_s0_lam5 | lora_cons_s0_lam5 | 0.006 | -0.025 | 0.042 | non distinguable | 0.048 |

## Robustesse (F1 relatif moyen)
| statut | famille | car_w_s0_lam5 | efficientnet_b0_sampler_s0 | lora_ce_s0 |
|---|---|---|---|---|
| non vue | jpeg_quality | 0.879 | 0.716 | 0.839 |
| non vue | noise | 0.881 | 0.742 | 0.825 |
| partielle (RandomErasing dans t0, comme les CNN) | occlusion | 0.888 | 0.735 | 0.853 |
| vue | blur | 0.867 | 0.609 | 0.859 |
| vue | brightness | 0.881 | 0.661 | 0.868 |
| vue | contrast | 0.969 | 0.889 | 0.941 |

## XAI ViT
| run | n | précision échantillon | pointing game | hasard (aire masque) | masse hors lésion | carte uniforme (1 - aire) | deletion AUC (bas = mieux) | insertion AUC (haut = mieux) | sanité Spearman après tout randomiser |
|---|---|---|---|---|---|---|---|---|---|
| lora_ce_s0 | 130 | 0.715 | 0.300 | 0.154 | 0.787 | 0.846 | 0.441 | 0.776 | -0.026 |
| car_w_s0_lam5 | 130 | 0.731 | 0.331 | 0.154 | 0.770 | 0.846 | 0.498 | 0.725 | -0.115 |