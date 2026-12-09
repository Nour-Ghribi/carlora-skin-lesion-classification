"""Collect the local experiments into small result tables under results/local/ (no weights, no images).

    python scripts/summarize_local.py
"""
import json, shutil, sys
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import carlora_local as cl   # noqa: E402

OUT = cl.REPO / "results" / "local"
METHOD = {"lora_ce": "LoRA + CE", "lora_cb": "LoRA + class-balanced CE", "lora_cons": "LoRA + consistency",
          "car": "CAR-LoRA (uniform)", "car_w": "CAR-LoRA (weighted)"}


def method_of(run):
    return run.rsplit("_s", 1)[0]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(cl.EVAL_DIR.glob("*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8")); r = m["raw"]; run = f.parent.name
        rows.append({"run": run, "method": METHOD[method_of(run)], "seed": int(run.rsplit("_s", 1)[1].split("_")[0]),
                     "trained_on": m.get("trained_on", "local"), "f1_macro": m["f1_macro"],
                     "f1_ci_low": r["ci95"]["f1_macro"][0], "f1_ci_high": r["ci95"]["f1_macro"][1],
                     "balanced_acc": m["balanced_acc"], "auroc_macro": m["auroc_macro"],
                     "malignant_auroc": r["binary_malignant"]["auroc"], "mel_sens": m["mel_sens"],
                     "ece_after_ts": m["ece_after"]})
    H = pd.DataFrame(rows).sort_values(["method", "seed"]); H.to_csv(OUT / "ham10000_test_all_runs.csv", index=False)
    num = ["f1_macro", "balanced_acc", "auroc_macro", "malignant_auroc", "mel_sens", "ece_after_ts"]
    HA = H.groupby("method")[num].agg(["mean", "std", "count"]).round(4); HA.to_csv(OUT / "ham10000_test_by_method.csv")

    ext = cl.RUNS / "external" / "bcn20000"
    E = pd.read_csv(ext / "results_all_runs.csv")
    E["method"] = [("CNN EfficientNet-B0 (reference)" if r.startswith("efficientnet") else METHOD[method_of(r)]) for r in E.run]
    E.to_csv(OUT / "bcn20000_external_all_runs.csv", index=False)
    enum = ["f1_macro", "balanced_acc", "mel_auroc", "mel_sens_at_spec90", "malignant_auroc"]
    EA = E.groupby("method")[enum].agg(["mean", "std", "count"]).round(4); EA.to_csv(OUT / "bcn20000_external_by_method.csv")
    for f in ["paired_bootstrap.csv", "summary.json"]:
        shutil.copy2(ext / f, OUT / f"bcn20000_{f}")
    for f in cl.RUNS.glob("repro_check_*.json"):
        shutil.copy2(f, OUT / f.name)
    for d in sorted(cl.VIT_DIR.glob("*/")):   # training curves and configs of the new local runs
        for f in ["config.json", "history.csv", "DONE.json"]:
            if (d / f).exists():
                (OUT / "runs" / d.name).mkdir(parents=True, exist_ok=True); shutil.copy2(d / f, OUT / "runs" / d.name / f)

    def fmt(t, col):
        return t[col].apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f} (n={int(r['count'])})" if r["count"] > 1
                            else f"{r['mean']:.3f} (n=1)", axis=1)
    print("HAM10000 test (all runs evaluated on this machine)")
    print(pd.DataFrame({c: fmt(HA, c) for c in ["f1_macro", "balanced_acc", "mel_sens"]}).sort_values("f1_macro").to_string())
    print("\nBCN20000 external")
    print(pd.DataFrame({c: fmt(EA, c) for c in enum}).sort_values("f1_macro").to_string())
    print("\nwritten to", OUT)


if __name__ == "__main__":
    main()
