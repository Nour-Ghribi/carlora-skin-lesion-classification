"""External validation of the HAM10000-trained models on BCN20000 (ISIC Archive collection 249).

    python scripts/external_eval.py --data ../external/bcn20000

Steps
1. Map BCN20000 diagnoses to the 7 HAM10000 classes (mapping below, frozen before
   any model is run). Diagnoses with no HAM10000 counterpart are excluded.
2. Remove any BCN image that is a perceptual near-duplicate (Hamming <= 4, same
   rule as phase 1) of a HAM10000 image.
3. Run every available model: DINOv2 + LoRA runs in $CARLORA_RUNS/drive/vit_runs and
   $CARLORA_RUNS/vit_runs, and the reference CNN in $CARLORA_RUNS/drive/ckpt/best.pt.
4. Metrics on the external set, 95% CIs by bootstrap over lesions, paired bootstrap
   between methods. Outputs in $CARLORA_RUNS/external/bcn20000/.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np, pandas as pd, torch, timm
from PIL import Image
from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import carlora_local as cl                                     # noqa: E402
from src.common import CLASSES, CLASS2IDX, K, softmax           # noqa: E402

# BCN20000 diagnosis_3 -> HAM10000 class. HAM "bkl" covers seborrheic keratosis, solar lentigo and
# lichen-planus-like keratosis; HAM "akiec" covers actinic keratosis and Bowen's disease (SCC in situ).
MAP = {"Nevus": "nv", "Melanoma, NOS": "mel", "Basal cell carcinoma": "bcc",
       "Seborrheic keratosis": "bkl", "Solar lentigo": "bkl", "Lichen planus like keratosis": "bkl",
       "Solar or actinic keratosis": "akiec", "Dermatofibroma": "df"}
# Excluded: "Melanoma metastasis" (not a primary skin lesion in HAM10000), "Scar" (no HAM class),
# "Squamous cell carcinoma, NOS" (invasive SCC is not in HAM10000; reported separately).
MAL = [CLASS2IDX[c] for c in ["akiec", "bcc", "mel"]]
N_BOOT = 1000


def build_table(data):
    meta = pd.read_csv(data / "metadata.csv")
    meta["path"] = meta.isic_id.map(lambda i: str(data / "images" / f"{i}.jpg"))
    meta["dx"] = meta.diagnosis_3.map(MAP)
    meta["group"] = meta.lesion_id.fillna(meta.isic_id)
    out = data / "phash.npy"
    if out.exists():
        ph = np.load(out)
    else:
        import imagehash
        ph = np.array([int(str(imagehash.phash(Image.open(p).convert("RGB"))), 16) for p in meta.path], dtype=np.uint64)
        np.save(out, ph)
    meta["phash"] = ph
    ham = pd.read_csv(cl.SPLITS).phash.astype("uint64").values
    near = np.zeros(len(meta), bool)
    for i in range(0, len(meta), 512):
        d = np.bitwise_count(meta.phash.values[i:i + 512, None] ^ ham[None, :])
        near[i:i + 512] = (d <= 4).any(1)
    meta["near_dup_ham"] = near
    return meta


@torch.no_grad()
def logits_for(model, frame):
    model.eval(); out = []
    for b in cl.eval_loader(frame.assign(label=0)):
        with cl.amp_ctx():
            out.append(model(b[0].to(cl.DEV, non_blocking=True)).float().cpu())
    return torch.cat(out).numpy()


def metrics(lg, y, present):
    p = softmax(lg); pred = p.argmax(1)
    f1 = f1_score(y, pred, labels=present, average="macro", zero_division=0)
    sens = {CLASSES[k]: float((pred[y == k] == k).mean()) for k in present}
    yb = np.isin(y, MAL); sb = p[:, MAL].sum(1)
    mel = y == CLASS2IDX["mel"]; pm = p[:, CLASS2IDX["mel"]]
    out = {"n": int(len(y)), "f1_macro": float(f1), "balanced_acc": float(np.mean(list(sens.values()))),
           "accuracy": float((pred == y).mean()), "sensitivity": sens,
           "pred_vasc_rate": float((pred == CLASS2IDX["vasc"]).mean()),
           "malignant_auroc": float(roc_auc_score(yb, sb)), "mel_auroc": float(roc_auc_score(mel, pm)),
           "confusion_matrix": confusion_matrix(y, pred, labels=range(K)).tolist()}
    for spec in (0.8, 0.9):   # melanoma sensitivity at a fixed specificity, threshold set on this set's non-melanomas
        thr = np.quantile(pm[~mel], spec); out[f"mel_sens_at_spec{int(spec * 100)}"] = float((pm[mel] > thr).mean())
    return out


def boot(fn, y, groups, n=N_BOOT, seed=0):
    rng = np.random.default_rng(seed); ug = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in ug}
    v = [fn(np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])) for _ in range(n)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    a = ap.parse_args()
    out = cl.RUNS / "external" / a.data.name; (out / "logits").mkdir(parents=True, exist_ok=True)

    meta = build_table(a.data)
    keep = meta.dx.notna() & ~meta.near_dup_ham & (meta.image_type == "dermoscopic")
    excluded = meta[~keep].assign(reason=lambda d: np.where(d.near_dup_ham, "near-duplicate of HAM10000",
                                                           np.where(d.dx.isna(), "no HAM10000 class", "not dermoscopic")))
    ev = meta[keep].reset_index(drop=True); ev["label"] = ev.dx.map(CLASS2IDX)
    scc = meta[(meta.diagnosis_3 == "Squamous cell carcinoma, NOS") & ~meta.near_dup_ham].reset_index(drop=True)
    y, groups = ev.label.values, ev.group.values
    present = sorted(set(y))
    summary = {"n_total": int(len(meta)), "n_eval": int(len(ev)), "n_near_dup_ham": int(meta.near_dup_ham.sum()),
               "excluded_by_diagnosis": excluded[excluded.reason == "no HAM10000 class"].diagnosis_3.value_counts().to_dict(),
               "class_counts": ev.dx.value_counts().to_dict(), "mapping": MAP}
    print(json.dumps(summary, indent=1))
    ev.drop(columns=["url"]).to_csv(out / "eval_set.csv", index=False)

    models = {}
    for root in [cl.RUNS / "drive" / "vit_runs", cl.VIT_DIR]:
        for d in sorted(root.glob("*/best_trainable.pt")):
            run = d.parent.name
            if "lam1" in run or (root == cl.VIT_DIR and not (d.parent / "DONE.json").exists()):
                continue      # λ-search run (never tested) or unfinished local run
            models.setdefault(run, ("vit", d))
    cnn = cl.RUNS / "drive" / "ckpt" / "best.pt"
    if cnn.exists():
        models["efficientnet_b0_sampler_s0"] = ("cnn", cnn)

    rows, LG = [], {}
    for run, (kind, w) in models.items():
        f = out / "logits" / f"{run}.npy"
        if not f.exists():
            cl.thermal_guard(f"[external {run}]")
            if kind == "vit":
                m = cl.load_vit(w)
            else:
                m = timm.create_model("efficientnet_b0", pretrained=False, num_classes=K, drop_rate=0.2)
                m.load_state_dict(torch.load(w, map_location="cpu", weights_only=True)); m = m.to(cl.DEV)
            np.save(f, np.concatenate([logits_for(m, ev), logits_for(m, scc) if len(scc) else np.zeros((0, K))]))
            del m; torch.cuda.empty_cache()
        lg_all = np.load(f); lg, lg_scc = lg_all[:len(ev)], lg_all[len(ev):]; LG[run] = lg
        m = metrics(lg, y, present)
        pred = lg.argmax(1)
        m["ci95_f1_macro"] = boot(lambda i: f1_score(y[i], pred[i], labels=present, average="macro", zero_division=0), y, groups)
        m["ci95_mel_auroc"] = boot(lambda i: roc_auc_score(y[i] == CLASS2IDX["mel"], softmax(lg[i])[:, CLASS2IDX["mel"]]), y, groups, n=300)
        if len(scc):
            ps = lg_scc.argmax(1)
            m["scc_predicted_as"] = {CLASSES[k]: float((ps == k).mean()) for k in range(K)}
        method = "CNN EfficientNet-B0 (sampler)" if kind == "cnn" else run.split("_s")[0]
        rows.append({"run": run, "method": method, "f1_macro": m["f1_macro"], "ci_low": m["ci95_f1_macro"][0],
                     "ci_high": m["ci95_f1_macro"][1], "balanced_acc": m["balanced_acc"], "mel_auroc": m["mel_auroc"],
                     "mel_sens_at_spec80": m["mel_sens_at_spec80"], "mel_sens_at_spec90": m["mel_sens_at_spec90"],
                     "malignant_auroc": m["malignant_auroc"], "pred_vasc_rate": m["pred_vasc_rate"],
                     **{f"sens_{c}": v for c, v in m["sensitivity"].items()}})
        cl.save_json(m, out / f"metrics_{run}.json")
        print(f"{run:24s} F1 {m['f1_macro']:.3f} [{m['ci95_f1_macro'][0]:.3f}, {m['ci95_f1_macro'][1]:.3f}]  "
              f"bal.acc {m['balanced_acc']:.3f}  mel AUROC {m['mel_auroc']:.3f}", flush=True)

    R = pd.DataFrame(rows); R.to_csv(out / "results_all_runs.csv", index=False)
    num = [c for c in R.columns if c not in ("run", "method", "ci_low", "ci_high")]
    A = R.groupby("method")[num].agg(["mean", "std", "count"]); A.to_csv(out / "results_by_method.csv")
    print(A[["f1_macro", "balanced_acc", "mel_auroc", "mel_sens_at_spec90"]].round(3).to_string())

    pairs = [("car_w_s0_lam5", "lora_ce_s0"), ("car_w_s0_lam5", "efficientnet_b0_sampler_s0"),
             ("lora_ce_s0", "efficientnet_b0_sampler_s0")]
    P = []
    for A_, B_ in pairs:
        if A_ in LG and B_ in LG:
            pa, pb = LG[A_].argmax(1), LG[B_].argmax(1)
            fd = lambda i: f1_score(y[i], pa[i], labels=present, average="macro", zero_division=0) - \
                f1_score(y[i], pb[i], labels=present, average="macro", zero_division=0)
            lo, hi = boot(fd, y, groups, n=2000)
            P.append({"A": A_, "B": B_, "delta_f1_macro": fd(np.arange(len(y))), "ci_low": lo, "ci_high": hi,
                      "verdict": "A > B" if lo > 0 else ("A < B" if hi < 0 else "not distinguishable")})
    pd.DataFrame(P).to_csv(out / "paired_bootstrap.csv", index=False); print(pd.DataFrame(P).round(3).to_string())
    cl.save_json(summary, out / "summary.json")


if __name__ == "__main__":
    main()
