"""Local (non-Colab) runner for the phase-2 CAR-LoRA experiments.

Same model, losses, augmentations, hyperparameters and split as
notebooks/CARLoRA_FINAL_v3.ipynb (sections 6-8 and 13), so runs made here are
directly comparable to the Colab runs. Differences that remain: GPU model and
AMP precision (bf16 on Ampere/Ada GPUs, fp16 on a T4), and data-loader order.

Usage (from the repository root):
    python scripts/carlora_local.py train --variant car --seed 1 --lam 5
    python scripts/carlora_local.py test  --run car_s1_lam5
    python scripts/carlora_local.py bench --variant car_w

Outputs go to $CARLORA_RUNS (default: ../carlora_local_runs next to the repo).
"""
import argparse, contextlib, functools, hashlib, json, math, os, random, sys, time
from pathlib import Path

import numpy as np, pandas as pd, torch, torch.nn.functional as F
import timm, peft
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from sklearn.metrics import f1_score, balanced_accuracy_score, recall_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "cnn_baseline"))
from src.common import CLASSES, K, MEAN, STD                      # noqa: E402
from src.evaluate import compute_metrics, bootstrap_ci, fit_temperature  # noqa: E402
from src.data.dataset import get_transforms                       # noqa: E402

# ---- configuration frozen in the notebook (do not change for comparable runs) ----
SPLITS = REPO / "cnn_baseline" / "outputs" / "skin-xai-runs" / "splits.csv"
EXPECTED_SPLITS_SHA256 = "0a0c8fcdc7628b85681415011172f22b0d36c8df56b9a34314a158346457c131"
KAGGLE_DATASET = "kmader/skin-cancer-mnist-ham10000"
BACKBONE = "vit_small_patch14_reg4_dinov2.lvd142m"
IMG = 224
LORA_R, LORA_ALPHA, LORA_DROPOUT = 8, 16, 0.1
LORA_TARGET_REGEX = r".*blocks\.\d+\.attn\.(qkv|proj)"
EPOCHS, PATIENCE, WARMUP_EPOCHS = 15, 5, 1
LR_LORA, LR_HEAD, WEIGHT_DECAY = 5e-4, 1e-3, 1e-4
BATCH = 32            # notebook rule: 32 on GPUs under 30 GB (T4 included)
CB_BETA = 0.999
N_BOOT = 1000
VARIANTS = {
    "lora_ce":   dict(sup="ce", cons=False, weighted=False),
    "lora_cb":   dict(sup="cb", cons=False, weighted=False),
    "lora_cons": dict(sup="ce", cons=True,  weighted=False),
    "car":       dict(sup="cb", cons=True,  weighted=False),
    "car_w":     dict(sup="cb", cons=True,  weighted=True),
}

RUNS = Path(os.environ.get("CARLORA_RUNS", REPO.parent / "carlora_local_runs"))
VIT_DIR, EVAL_DIR = RUNS / "vit_runs", RUNS / "final_eval"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP_DTYPE = None
if DEV.type == "cuda":
    AMP_DTYPE = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
NUM_WORKERS = min(8, os.cpu_count() or 2)


MAX_TEMP = int(os.environ.get("CARLORA_MAX_TEMP", "83"))      # pause training at or above this GPU temperature (°C)
RESUME_TEMP = int(os.environ.get("CARLORA_RESUME_TEMP", "70"))


def gpu_temp():
    try:
        import subprocess
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return int(r.stdout.split()[0])
    except Exception:
        return None


def thermal_guard(tag=""):
    """Blocks while the GPU is too hot, so a laptop running overnight does not cook itself."""
    t = gpu_temp()
    if t is None or t < MAX_TEMP:
        return
    print(f"{tag} GPU at {t} °C >= {MAX_TEMP}: pausing until <= {RESUME_TEMP} °C", flush=True)
    while t is not None and t > RESUME_TEMP:
        time.sleep(20); t = gpu_temp()
    print(f"{tag} GPU back to {t} °C: resuming", flush=True)


def amp_ctx():
    return torch.autocast("cuda", dtype=AMP_DTYPE) if AMP_DTYPE is not None else contextlib.nullcontext()


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- data
def load_split(verify_md5=True):
    if sha256(SPLITS) != EXPECTED_SPLITS_SHA256:
        raise RuntimeError("splits.csv differs from the audited split")
    df = pd.read_csv(SPLITS)
    root = Path(os.environ["HAM10000_DIR"]) if os.environ.get("HAM10000_DIR") else None
    if root is None:
        import kagglehub
        root = Path(kagglehub.dataset_download(KAGGLE_DATASET))
    paths = {}
    for p in sorted(root.rglob("*.jpg")):
        paths.setdefault(p.stem, p)
    missing = [i for i in df.image_id if i not in paths]
    if missing:
        raise RuntimeError(f"{len(missing)} HAM10000 images missing under {root}, e.g. {missing[:3]}")
    df["path"] = df.image_id.map(lambda k: str(paths[k]))
    if verify_md5:
        stamp = RUNS / "md5_ok.json"
        if not (stamp.exists() and json.loads(stamp.read_text())["root"] == str(root)):
            bad = [r.image_id for r in df.itertuples() if hashlib.md5(open(r.path, "rb").read()).hexdigest() != r.md5]
            if bad:
                raise RuntimeError(f"{len(bad)} images do not match the MD5 in splits.csv, e.g. {bad[:3]}")
            RUNS.mkdir(parents=True, exist_ok=True); save_json({"root": str(root), "n": len(df)}, stamp)
    tr, va, te = (df[df.split == s].reset_index(drop=True) for s in ["train", "val", "test"])
    counts = np.bincount(tr.label, minlength=K)
    w = (1 - CB_BETA) / (1 - CB_BETA ** counts); w = w / w.sum() * K
    return tr, va, te, torch.tensor(w, dtype=torch.float32)


class HamDataset(Dataset):
    def __init__(self, frame, tf, tf2=None):
        self.paths, self.y = frame.path.tolist(), frame.label.values.astype(int)
        self.tf, self.tf2 = tf, tf2

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.tf2 is not None:
            return self.tf(img), self.tf2(img), self.y[i]
        return self.tf(img), self.y[i]


class Rot90:
    def __call__(self, img):
        return img.rotate(90 * random.randint(0, 3))


TF_T0 = get_transforms(True, IMG)
TF_T1 = T.Compose([   # consistency view: no noise, no JPEG, no occlusion (kept "unseen" for robustness)
    T.Resize((IMG, IMG)), T.RandomResizedCrop(IMG, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(), Rot90(), T.RandomRotation(30),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.0, hue=0.02),
    T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.0))], p=0.3),
    T.ToTensor(), T.Normalize(MEAN, STD)])


def _worker_init(seed, wid):   # module-level so it can be pickled by Windows' spawn
    s = seed * 1000 + wid; np.random.seed(s); random.seed(s)


def eval_loader(frame, bs=None):
    return DataLoader(HamDataset(frame, get_transforms(False, IMG)), batch_size=bs or 2 * BATCH, shuffle=False,
                      num_workers=NUM_WORKERS, pin_memory=DEV.type == "cuda")


def train_loader(frame, variant, seed):
    ds = HamDataset(frame, TF_T0, TF_T1 if VARIANTS[variant]["cons"] else None)
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(ds, batch_size=BATCH, shuffle=True, drop_last=True, generator=g,
                      worker_init_fn=functools.partial(_worker_init, seed), num_workers=NUM_WORKERS,
                      pin_memory=DEV.type == "cuda", persistent_workers=NUM_WORKERS > 0)


@torch.no_grad()
def predict(model, loader):
    model.eval(); out = []
    for b in loader:
        with amp_ctx():
            out.append(model(b[0].to(DEV, non_blocking=True)).float().cpu())
    return torch.cat(out).numpy()


# ---------------------------------------------------------------- model and losses
def build_lora(pretrained=True):
    base = timm.create_model(BACKBONE, pretrained=pretrained, num_classes=K, img_size=IMG)
    cfg = peft.LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, bias="none",
                          target_modules=LORA_TARGET_REGEX, modules_to_save=["head"])
    return peft.get_peft_model(base, cfg)


def trainable_state(model):
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def load_vit(weights):
    m = build_lora()
    _, unexpected = m.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=False)
    assert not unexpected, unexpected
    return m.to(DEV).eval()


def js_consistency(z0, z1, y, weighted, cbw):
    p0, p1 = F.softmax(z0.float(), 1), F.softmax(z1.float(), 1)
    logm = ((p0 + p1) / 2).clamp_min(1e-7).log()
    js = 0.5 * (F.kl_div(logm, p0, reduction="none").sum(1) + F.kl_div(logm, p1, reduction="none").sum(1))
    a = cbw[y] if weighted else torch.ones_like(js)
    return (a * js).sum() / a.sum()


def train_step(model, batch, v, lam_t, cbw):
    w = cbw if v["sup"] == "cb" else None
    if v["cons"]:
        x0, x1, y = batch; y = y.to(DEV)
        with amp_ctx():
            z0, z1 = model(torch.cat([x0, x1]).to(DEV, non_blocking=True)).chunk(2)
        ls = F.cross_entropy(z0.float(), y, weight=w); lc = js_consistency(z0, z1, y, v["weighted"], cbw)
        return ls + lam_t * lc, ls.item(), lc.item()
    x0, y = batch; y = y.to(DEV)
    with amp_ctx():
        z0 = model(x0.to(DEV, non_blocking=True))
    ls = F.cross_entropy(z0.float(), y, weight=w)
    return ls, ls.item(), 0.0


def make_opt_sched(model, steps_per_epoch, epochs):
    lora = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    head = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    opt = torch.optim.AdamW([{"params": lora, "lr": LR_LORA}, {"params": head, "lr": LR_HEAD}], weight_decay=WEIGHT_DECAY)
    total, warm = steps_per_epoch * epochs, max(1, steps_per_epoch * WARMUP_EPOCHS)
    f = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    return opt, torch.optim.lr_scheduler.LambdaLR(opt, f)


def run_name(variant, seed, lam):
    return f"{variant}_s{seed}" + (f"_lam{lam:g}" if VARIANTS[variant]["cons"] else "")


# ---------------------------------------------------------------- commands
def cmd_train(a):
    v = VARIANTS[a.variant]; lam = a.lam if v["cons"] else 0.0
    name = run_name(a.variant, a.seed, lam); out = VIT_DIR / name; out.mkdir(parents=True, exist_ok=True)
    if (out / "DONE.json").exists():
        print(f"[{name}] already finished:", (out / "DONE.json").read_text()); return
    TR, VA, _, cbw = load_split(); cbw = cbw.to(DEV); YV = VA.label.values
    seed_everything(a.seed); model = build_lora().to(DEV)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    loader, val_ld = train_loader(TR, a.variant, a.seed), eval_loader(VA)
    spe = len(loader); opt, sched = make_opt_sched(model, spe, EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
    st = {"epoch": 0, "step": 0, "best_f1": -1.0, "best_epoch": -1, "bad": 0, "collapse": 0, "history": []}
    if (out / "last.pt").exists():
        ck = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ck["trainable"], strict=False); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"]); st = ck["state"]
        print(f"[{name}] resuming at epoch {st['epoch']}")
    save_json({"run": name, "variant": a.variant, **v, "seed": a.seed, "lambda": lam, "epochs": EPOCHS,
               "patience": PATIENCE, "warmup_epochs": WARMUP_EPOCHS, "lr_lora": LR_LORA, "lr_head": LR_HEAD,
               "weight_decay": WEIGHT_DECAY, "batch": BATCH, "img": IMG, "backbone": BACKBONE,
               "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT, "targets": LORA_TARGET_REGEX},
               "cb_beta": CB_BETA, "cb_weights": cbw.tolist(), "trainable_params": n_trainable,
               "splits_sha256": EXPECTED_SPLITS_SHA256, "runner": "scripts/carlora_local.py",
               "versions": {"torch": torch.__version__, "timm": timm.__version__, "peft": peft.__version__,
                            "gpu": torch.cuda.get_device_name(0) if DEV.type == "cuda" else "cpu",
                            "amp": str(AMP_DTYPE)}}, out / "config.json")
    if DEV.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    status = "finished"
    for ep in range(st["epoch"], EPOCHS):
        model.train(); t0 = time.time(); agg = np.zeros(3); n = 0; nonfinite = 0
        for bi, batch in enumerate(loader):
            if bi % 25 == 0:
                thermal_guard(f"[{name}]")
            lam_t =lam * min(1.0, (st["step"] + 1) / max(1, spe * WARMUP_EPOCHS))
            loss, ls, lc = train_step(model, batch, v, lam_t, cbw)
            if not torch.isfinite(loss):
                nonfinite += 1; opt.zero_grad(set_to_none=True)
                if nonfinite > 10:
                    raise RuntimeError(f"[{name}] repeated non-finite loss")
                continue
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            st["step"] += 1; agg += [loss.item(), ls, lc]; n += 1
        t_train = time.time() - t0
        lv = predict(model, val_ld); pv = lv.argmax(1)
        f1 = f1_score(YV, pv, average="macro"); dist = np.bincount(pv, minlength=K) / len(pv)
        rec = recall_score(YV, pv, labels=range(K), average=None, zero_division=0)
        collapsed = ep >= WARMUP_EPOCHS and (dist.max() > 0.9 or (dist > 0).sum() < 3)
        st["collapse"] = st["collapse"] + 1 if collapsed else 0
        row = {"epoch": ep, "loss": agg[0] / max(n, 1), "loss_sup": agg[1] / max(n, 1), "loss_cons": agg[2] / max(n, 1),
               "val_f1_macro": f1, "val_bal_acc": balanced_accuracy_score(YV, pv), "train_sec": t_train,
               "nonfinite_steps": nonfinite, **{f"val_rec_{c}": float(r) for c, r in zip(CLASSES, rec)},
               **{f"val_pred_{c}": float(d) for c, d in zip(CLASSES, dist)}}
        st["history"].append({k: float(x) if isinstance(x, (np.floating, float)) else x for k, x in row.items()})
        improved = f1 > st["best_f1"]
        if improved:
            st.update(best_f1=float(f1), best_epoch=ep, bad=0)
            torch.save(trainable_state(model), out / "best_trainable.pt"); np.save(out / "val_logits.npy", lv)
        else:
            st["bad"] += 1
        st["epoch"] = ep + 1
        torch.save({"trainable": trainable_state(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "state": st}, out / "last.pt")
        pd.DataFrame(st["history"]).to_csv(out / "history.csv", index=False)
        print(f"[{name}] ep {ep:2d} loss {row['loss']:.3f} (sup {row['loss_sup']:.3f}, cons {row['loss_cons']:.3f}) "
              f"| val F1 {f1:.4f}{' *' if improved else ''} | max class {dist.max():.2f} | {t_train:.0f}s", flush=True)
        if st["collapse"] >= 3:
            status = "collapse"; break
        if st["bad"] >= PATIENCE:
            status = "early stop"; break
    peak = torch.cuda.max_memory_allocated() / 1e9 if DEV.type == "cuda" else 0.0
    done = {"status": status, "best_val_f1": st["best_f1"], "best_epoch": st["best_epoch"], "epochs_run": st["epoch"],
            "mean_epoch_sec": float(np.mean([h["train_sec"] for h in st["history"]])), "peak_mem_gb": round(peak, 2)}
    save_json(done, out / "DONE.json"); (out / "last.pt").unlink(missing_ok=True)
    print(f"[{name}] done:", done, flush=True)


def cmd_test(a):
    d = (RUNS / "drive" / "vit_runs" if a.drive else VIT_DIR) / a.run
    assert a.drive or (d / "DONE.json").exists(), f"{a.run} is not finished"
    _, VA, TE, _ = load_split()
    out = EVAL_DIR / a.run; out.mkdir(parents=True, exist_ok=True)
    model = load_vit(d / "best_trainable.pt")
    lt = predict(model, eval_loader(TE))
    if a.drive:   # Colab run re-evaluated here: validation logits recomputed on this machine too
        lv = predict(model, eval_loader(VA)); np.save(out / "val_logits.npy", lv)
    else:
        lv = np.load(d / "val_logits.npy")
    Tt = fit_temperature(lv, VA.label.values)
    raw, cal = compute_metrics(lt, TE.label.values, 1.0), compute_metrics(lt, TE.label.values, Tt)
    raw["ci95"] = bootstrap_ci(lt, TE.label.values, TE.group.values, 1.0, N_BOOT)
    res = {"T": Tt, "raw": raw, "calibrated": cal, "f1_macro": raw["f1_macro"], "balanced_acc": raw["balanced_acc"],
           "auroc_macro": raw["auroc_macro"], "ece_before": raw["ece"], "ece_after": cal["ece"],
           "mel_sens": raw["sensitivity"]["mel"], "trained_on": "colab" if a.drive else "local",
           "evaluated_on": torch.cuda.get_device_name(0) if DEV.type == "cuda" else "cpu"}
    if not a.drive:
        res["config"] = json.loads((d / "config.json").read_text(encoding="utf-8"))
    np.save(out / "test_logits.npy", lt); save_json(res, out / "metrics.json")
    print(f"[{a.run}] test macro-F1 {res['f1_macro']:.4f}  bal. acc. {res['balanced_acc']:.4f}  "
          f"CI95 {np.round(raw['ci95']['f1_macro'], 3)}")


def cmd_check(a):
    """Reproducibility check: recompute validation logits of a Colab run locally and compare."""
    d = RUNS / "drive" / "vit_runs" / a.run
    _, VA, _, _ = load_split()
    lv = predict(load_vit(d / "best_trainable.pt"), eval_loader(VA)); ref = np.load(d / "val_logits.npy")
    agree = float((lv.argmax(1) == ref.argmax(1)).mean())
    f_loc, f_ref = f1_score(VA.label, lv.argmax(1), average="macro"), f1_score(VA.label, ref.argmax(1), average="macro")
    res = {"run": a.run, "val_f1_local": f_loc, "val_f1_colab": f_ref, "argmax_agreement": agree,
           "max_abs_logit_diff": float(np.abs(lv - ref).max())}
    save_json(res, RUNS / f"repro_check_{a.run}.json"); print(json.dumps(res))


def cmd_bench(a):
    TR, _, _, cbw = load_split(); cbw = cbw.to(DEV); v = VARIANTS[a.variant]
    seed_everything(0); model = build_lora().to(DEV); loader = train_loader(TR, a.variant, 0)
    opt, _ = make_opt_sched(model, 10 ** 6, 1); scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
    model.train(); times = []; it = iter(loader)
    for i in range(25):
        t0 = time.time(); batch = next(it)
        loss, _, _ = train_step(model, batch, v, 1.0, cbw)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        if i >= 5:
            times.append(time.time() - t0)
    sec = float(np.mean(times))
    print(json.dumps({"variant": a.variant, "sec_per_batch": round(sec, 3), "epoch_min": round(sec * len(loader) / 60, 1),
                      "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2) if DEV.type == "cuda" else 0}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--variant", choices=VARIANTS, required=True)
    t.add_argument("--seed", type=int, required=True); t.add_argument("--lam", type=float, default=5.0)
    e = sub.add_parser("test"); e.add_argument("--run", required=True)
    e.add_argument("--drive", action="store_true", help="evaluate a Colab run from $CARLORA_RUNS/drive/vit_runs")
    b = sub.add_parser("bench"); b.add_argument("--variant", choices=VARIANTS, default="car_w")
    c = sub.add_parser("check"); c.add_argument("--run", default="car_w_s0_lam5")
    a = p.parse_args()
    print(f"device: {DEV} ({torch.cuda.get_device_name(0) if DEV.type == 'cuda' else 'cpu'}), amp: {AMP_DTYPE}, "
          f"workers: {NUM_WORKERS}, runs: {RUNS}", flush=True)
    {"train": cmd_train, "test": cmd_test, "bench": cmd_bench, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
