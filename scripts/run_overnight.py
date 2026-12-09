"""Unattended runner: external validation, extra seeds, test evaluation, final external validation.

    python scripts/run_overnight.py

Each step runs as its own process and is skipped when its output already exists, so the
runner can be stopped and restarted at any time. A failed step is retried once, then
skipped (the rest still runs). The GPU cools down between steps, and training pauses
itself when the GPU is too hot (see CARLORA_MAX_TEMP in carlora_local.py).
Log: $CARLORA_RUNS/overnight.log
"""
import subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import carlora_local as cl   # noqa: E402

PY, HERE = sys.executable, Path(__file__).resolve().parent
EXTERNAL = Path(cl.REPO.parent / "external" / "bcn20000")
SEEDS = [("lora_cb", s) for s in (1, 2)] + [("lora_cons", s) for s in (1, 2)] + [("car", s) for s in (1, 2)]
LOG = cl.RUNS / "overnight.log"


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}"
    print(line, flush=True); LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def step(name, args, done_if=None):
    if done_if is not None and done_if.exists():
        log(f"skip  {name} (already done)"); return True
    for attempt in (1, 2):
        cl.thermal_guard(f"[before {name}]")
        log(f"start {name} (attempt {attempt})"); t0 = time.time()
        with open(cl.RUNS / f"log_{name}.txt", "a", encoding="utf-8") as out:
            rc = subprocess.run([PY, *args], cwd=cl.REPO, stdout=out, stderr=subprocess.STDOUT).returncode
        log(f"end   {name}: exit {rc} after {(time.time() - t0) / 60:.1f} min")
        time.sleep(60)   # cool-down between steps
        if rc == 0:
            return True
    log(f"FAILED {name}: skipped, see log_{name}.txt"); return False


def main():
    log("==== overnight run started")
    step("repro_check", [str(HERE / "carlora_local.py"), "check", "--run", "car_w_s0_lam5"],
         cl.RUNS / "repro_check_car_w_s0_lam5.json")
    step("external_1", [str(HERE / "external_eval.py"), "--data", str(EXTERNAL)])
    for variant, seed in SEEDS:
        name = cl.run_name(variant, seed, 5.0)
        if step(f"train_{name}", [str(HERE / "carlora_local.py"), "train", "--variant", variant, "--seed", str(seed), "--lam", "5"],
                cl.VIT_DIR / name / "DONE.json"):
            step(f"test_{name}", [str(HERE / "carlora_local.py"), "test", "--run", name], cl.EVAL_DIR / name / "metrics.json")
    step("external_2", [str(HERE / "external_eval.py"), "--data", str(EXTERNAL)])
    log("==== overnight run finished")


if __name__ == "__main__":
    main()
