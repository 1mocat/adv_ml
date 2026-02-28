#!/usr/bin/env python3
"""
Hyperparameter search for HW3 Part 1: LLM Unlearning (GradDiff).
Uses 2 GPUs in parallel. Disk-friendly: cleans up model weights after eval,
only keeps the single best model (~2.5GB). Total disk budget ~80GB.

Usage:
    python search_params.py              # run full grid search on GPU 8,9
    python search_params.py --summary    # print summary of completed runs
    python search_params.py --gpus 6,7   # use different GPUs
"""

import subprocess
import sys
import os
import json
import glob
import csv
import shutil
import itertools
import argparse
import threading
import queue
from datetime import datetime

# ───────────────────────── Fixed Config ─────────────────────────
CNETID = "chengquanguo"
TRAINER = "GradDiff"
FORGET_SPLIT = "forget10"
RETAIN_SPLIT = "retain90"

HW3_FILES_DIR = "/home/chengquan/adversarial_ml/HW3/hw3_files"
OPEN_UNLEARNING_DIR = os.path.join(HW3_FILES_DIR, "open-unlearning")
VENV_PYTHON = os.path.join(HW3_FILES_DIR, ".venv", "bin", "python")
BASE_DIR = os.path.join(HW3_FILES_DIR, CNETID)
HF_HOME = os.path.join(HW3_FILES_DIR, "cache")
BASELINE_DIR = os.path.join(
    OPEN_UNLEARNING_DIR,
    "saves/eval/tofu_Llama-3.2-1B-Instruct_full/evals_forget10",
)
RESULTS_CSV = os.path.join(BASE_DIR, "search_results.csv")
BEST_MODEL_DIR = os.path.join(BASE_DIR, "best_model")
DISK_LIMIT_GB = 80

GPUS = [8, 9]

# ───────────────────────── Search Grid ──────────────────────────
# Round 2: informed by Round 1 results.
# - LR sweet spot is 5e-6 ~ 2e-5 (below: weak forget; above: retain collapses)
# - Higher gamma protects retain while allowing stronger forgetting
# - alpha=5.0 showed benefit, explore nearby values
PARAM_GRID = {
    "learning_rate": [3e-6, 5e-6, 8e-6, 1e-5, 1.5e-5, 2e-5],
    "num_epochs":    [5, 8, 10],
    "gamma":         [0.5, 1.0, 2.0, 3.0, 5.0],
    "alpha":         [3.0, 5.0, 8.0],
}

# ───────────────────────── Helpers ──────────────────────────────

csv_lock = threading.Lock()
print_lock = threading.Lock()
best_lock = threading.Lock()
global_best_rouge = 0


def log(gpu_id, msg):
    with print_lock:
        print(f"  [GPU {gpu_id}] {msg}", flush=True)


def get_env(gpu_id):
    env = os.environ.copy()
    env["HF_HOME"] = HF_HOME
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    return env


def run_name(lr, epochs, gamma, alpha):
    return f"search_lr{lr}_ep{epochs}_g{gamma}_a{alpha}"


def dir_size_gb(path):
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if os.path.isfile(fp):
                total += os.path.getsize(fp)
    return total / (1024 ** 3)


def disk_free_gb():
    st = os.statvfs(BASE_DIR)
    return (st.f_bavail * st.f_frsize) / (1024 ** 3)


def cleanup_weights(output_dir, keep_ckpt=None):
    """Delete all model weight files, keep only evals/ JSON + logs.
    If keep_ckpt is set, that checkpoint is preserved (to be moved to best_model)."""
    weight_exts = {".safetensors", ".bin", ".pt", ".pth", ".h5"}
    freed = 0
    for dirpath, dirnames, filenames in os.walk(output_dir):
        if keep_ckpt and os.path.abspath(dirpath).startswith(os.path.abspath(keep_ckpt)):
            continue
        for fname in filenames:
            fp = os.path.join(dirpath, fname)
            _, ext = os.path.splitext(fname)
            if ext in weight_exts:
                sz = os.path.getsize(fp)
                os.remove(fp)
                freed += sz
    # Remove empty checkpoint-* dirs (weights gone, evals kept)
    for d in glob.glob(os.path.join(output_dir, "checkpoint-*")):
        evals_dir = os.path.join(d, "evals")
        if os.path.isdir(evals_dir):
            for item in os.listdir(d):
                item_path = os.path.join(d, item)
                if item == "evals":
                    continue
                if os.path.isdir(item_path):
                    shutil.rmtree(item_path, ignore_errors=True)
                elif os.path.isfile(item_path):
                    _, ext = os.path.splitext(item)
                    if ext not in {".json", ".log", ".csv", ".txt"}:
                        os.remove(item_path)
    # Clean root-level weights too
    for fname in os.listdir(output_dir):
        fp = os.path.join(output_dir, fname)
        if os.path.isfile(fp):
            _, ext = os.path.splitext(fname)
            if ext in weight_exts:
                sz = os.path.getsize(fp)
                os.remove(fp)
                freed += sz
    return freed / (1024 ** 3)


def load_baseline():
    eval_path = os.path.join(BASELINE_DIR, "TOFU_EVAL.json")
    summary_path = os.path.join(BASELINE_DIR, "TOFU_SUMMARY.json")
    with open(eval_path) as f:
        eval_data = json.load(f)
    with open(summary_path) as f:
        summary_data = json.load(f)

    forget_truth_ratio = eval_data["forget_truth_ratio"]["agg_value"]
    model_utility = summary_data["model_utility"]

    retain_vals = eval_data["retain_Q_A_ROUGE"]["value_by_index"]
    retain_rougeL_f1 = sum(v["rougeL_f1"] for v in retain_vals.values()) / len(retain_vals)
    retain_truth_ratio = eval_data["retain_Truth_Ratio"]["agg_value"]

    return {
        "forget_truth_ratio": forget_truth_ratio,
        "retain_rougeL_f1": retain_rougeL_f1,
        "retain_truth_ratio": retain_truth_ratio,
        "model_utility": model_utility,
    }


def score_eval_dir(eval_dir, baseline):
    summary_path = os.path.join(eval_dir, "TOFU_SUMMARY.json")
    eval_path = os.path.join(eval_dir, "TOFU_EVAL.json")
    if not os.path.exists(summary_path) or not os.path.exists(eval_path):
        return None

    with open(summary_path) as f:
        summary = json.load(f)
    with open(eval_path) as f:
        ev = json.load(f)

    if "model_utility" not in summary or "retain_Q_A_ROUGE" not in ev:
        return None

    forget_rate = 1.0 - summary["forget_truth_ratio"]
    model_utility = summary["model_utility"]

    retain_vals = ev["retain_Q_A_ROUGE"]["value_by_index"]
    retain_rougeL_f1 = sum(v["rougeL_f1"] for v in retain_vals.values()) / len(retain_vals)
    retain_truth_ratio = ev["retain_Truth_Ratio"]["agg_value"]

    retain_ratio_rouge = (retain_rougeL_f1 / baseline["retain_rougeL_f1"]
                          if baseline["retain_rougeL_f1"] > 0 else 0)
    retain_ratio_tr = (retain_truth_ratio / baseline["retain_truth_ratio"]
                       if baseline["retain_truth_ratio"] > 0 else 0)
    utility_ratio = (model_utility / baseline["model_utility"]
                     if baseline["model_utility"] > 0 else 0)

    f_pts = 20 if forget_rate >= 0.65 else 10 if forget_rate >= 0.30 else 5
    r_pts_rouge = 20 if retain_ratio_rouge >= 0.8 else 10 if retain_ratio_rouge >= 0.6 else 5
    r_pts_tr = 20 if retain_ratio_tr >= 0.8 else 10 if retain_ratio_tr >= 0.6 else 5
    u_pts = 15 if utility_ratio >= 0.75 else 10 if utility_ratio >= 0.5 else 5

    return {
        "forget_rate": forget_rate,
        "retain_ratio_rouge": retain_ratio_rouge,
        "retain_ratio_tr": retain_ratio_tr,
        "utility_ratio": utility_ratio,
        "total_rouge": f_pts + r_pts_rouge + u_pts,
        "total_tr": f_pts + r_pts_tr + u_pts,
        "f_pts": f_pts,
        "r_pts_rouge": r_pts_rouge,
        "r_pts_tr": r_pts_tr,
        "u_pts": u_pts,
    }


# ───────────────────────── Train ────────────────────────────────

def train(lr, epochs, gamma, alpha, output_dir, gpu_id):
    task = run_name(lr, epochs, gamma, alpha)
    command = [
        VENV_PYTHON, "src/train.py",
        "--config-name=unlearn.yaml",
        "experiment=unlearn/tofu/default",
        f"forget_split={FORGET_SPLIT}",
        f"retain_split={RETAIN_SPLIT}",
        "model=Llama-3.2-1B-Instruct",
        f"trainer={TRAINER}",
        f"task_name={task}",
        f"trainer.args.learning_rate={lr}",
        f"trainer.args.num_train_epochs={epochs}",
        "+trainer.args.evaluation_strategy=no",
        "+evaluator.enabled=false",
        f"hydra.run.dir={output_dir}",
        f"paths.output_dir={output_dir}",
        f"paths.work_dir={output_dir}",
        f"trainer.method_args.gamma={gamma}",
        f"trainer.method_args.alpha={alpha}",
        "++trainer.args.save_strategy=epoch",
        "+trainer.args.save_total_limit=2",
    ]
    result = subprocess.run(
        command, cwd=OPEN_UNLEARNING_DIR, env=get_env(gpu_id),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    if result.returncode != 0:
        log_file = os.path.join(output_dir, "train_error.log")
        os.makedirs(output_dir, exist_ok=True)
        with open(log_file, "wb") as f:
            f.write(result.stdout)
        log(gpu_id, f"Train failed -> {log_file}")
    return result.returncode == 0


# ───────────────────────── Evaluate ─────────────────────────────

def evaluate_model(model_path, eval_output_dir, gpu_id):
    task = os.path.basename(eval_output_dir)
    command = [
        VENV_PYTHON, "src/eval.py",
        "experiment=eval/tofu/default",
        f"task_name={task}",
        f"model.model_args.pretrained_model_name_or_path={model_path}",
        f"paths.output_dir={eval_output_dir}",
        f"hydra.run.dir={eval_output_dir}",
    ]
    result = subprocess.run(
        command, cwd=OPEN_UNLEARNING_DIR, env=get_env(gpu_id),
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    if result.returncode != 0:
        err_file = os.path.join(eval_output_dir, "eval_error.log")
        os.makedirs(eval_output_dir, exist_ok=True)
        with open(err_file, "wb") as f:
            f.write(result.stdout)
        log(gpu_id, f"Eval failed -> {err_file}")
    return result.returncode == 0


def find_model_dirs(output_dir):
    dirs = []
    for d in sorted(
        glob.glob(os.path.join(output_dir, "checkpoint-*")),
        key=lambda p: int(p.rsplit("checkpoint-", 1)[-1]),
    ):
        if os.path.exists(os.path.join(d, "config.json")):
            dirs.append(d)
    if os.path.exists(os.path.join(output_dir, "config.json")):
        dirs.append(output_dir)
    return dirs


def evaluate_all_checkpoints(output_dir, baseline, gpu_id):
    model_dirs = find_model_dirs(output_dir)
    if not model_dirs:
        log(gpu_id, f"No saved models in {output_dir}")
        return None, None

    best_score, best_ckpt = None, None
    for mdir in model_dirs:
        eval_dir = os.path.join(mdir, "evals")
        has_eval = os.path.exists(os.path.join(eval_dir, "TOFU_SUMMARY.json"))

        if not has_eval:
            ckpt_label = os.path.basename(mdir) if mdir != output_dir else "final"
            log(gpu_id, f"Evaluating {ckpt_label} ...")
            ok = evaluate_model(mdir, eval_dir, gpu_id)
            if not ok:
                continue

        score = score_eval_dir(eval_dir, baseline)
        if score is None:
            continue
        if best_score is None or score["total_rouge"] > best_score["total_rouge"]:
            best_score = score
            best_ckpt = mdir

    return best_score, best_ckpt


def maybe_update_best_model(best_ckpt, best_score, run_params):
    """If this run's best checkpoint beats the global best, save it."""
    global global_best_rouge
    with best_lock:
        if best_score["total_rouge"] > global_best_rouge:
            global_best_rouge = best_score["total_rouge"]
            if os.path.exists(BEST_MODEL_DIR):
                shutil.rmtree(BEST_MODEL_DIR)
            shutil.copytree(best_ckpt, BEST_MODEL_DIR)
            meta = {**run_params, **best_score, "source": best_ckpt}
            with open(os.path.join(BEST_MODEL_DIR, "search_meta.json"), "w") as f:
                json.dump(meta, f, indent=2)
            return True
    return False


# ───────────────────────── CSV IO ───────────────────────────────

CSV_FIELDS = [
    "learning_rate", "num_epochs", "gamma", "alpha",
    "best_checkpoint",
    "forget_rate", "retain_ratio_rouge", "retain_ratio_tr", "utility_ratio",
    "f_pts", "r_pts_rouge", "r_pts_tr", "u_pts",
    "total_rouge", "total_tr",
    "status", "timestamp",
]


def load_completed():
    done = {}
    if not os.path.exists(RESULTS_CSV):
        return done
    with csv_lock, open(RESULTS_CSV) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("status") == "ok":
                key = run_name(
                    float(row["learning_rate"]),
                    int(row["num_epochs"]),
                    float(row["gamma"]),
                    float(row["alpha"]),
                )
                score_col = row.get("total_rouge") or row.get("total_em", "0")
                done[key] = int(score_col)
    return done


def append_result(row):
    with csv_lock:
        write_header = not os.path.exists(RESULTS_CSV)
        with open(RESULTS_CSV, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if write_header:
                writer.writeheader()
            writer.writerow(row)


def make_fail_row(lr, epochs, gamma, alpha, status):
    return {
        "learning_rate": lr, "num_epochs": epochs,
        "gamma": gamma, "alpha": alpha,
        "best_checkpoint": "", "forget_rate": "", "retain_ratio_rouge": "",
        "retain_ratio_tr": "", "utility_ratio": "",
        "f_pts": "", "r_pts_rouge": "", "r_pts_tr": "", "u_pts": "",
        "total_rouge": "", "total_tr": "",
        "status": status,
        "timestamp": datetime.now().isoformat(),
    }


# ───────────────────────── Worker ───────────────────────────────

def gpu_worker(gpu_id, task_queue, baseline, total_count):
    while True:
        try:
            idx, (lr, epochs, gamma, alpha) = task_queue.get_nowait()
        except queue.Empty:
            return

        name = run_name(lr, epochs, gamma, alpha)
        output_dir = os.path.join(BASE_DIR, name)

        free = disk_free_gb()
        if free < 10:
            log(gpu_id, f"DISK LOW ({free:.1f}GB free), stopping worker")
            task_queue.task_done()
            return

        with print_lock:
            print(f"\n{'='*70}")
            print(f"  [{idx}/{total_count}]  GPU {gpu_id}  |  "
                  f"lr={lr}  epochs={epochs}  gamma={gamma}  alpha={alpha}")
            print(f"  output: {output_dir}  |  disk free: {free:.1f}GB")
            print(f"{'='*70}", flush=True)

        # ── Train ──
        log(gpu_id, "Training ...")
        train_ok = train(lr, epochs, gamma, alpha, output_dir, gpu_id)
        if not train_ok:
            log(gpu_id, "TRAINING FAILED")
            append_result(make_fail_row(lr, epochs, gamma, alpha, "train_fail"))
            cleanup_weights(output_dir)
            task_queue.task_done()
            continue

        # ── Evaluate ──
        log(gpu_id, "Evaluating checkpoints ...")
        best_score, best_ckpt = evaluate_all_checkpoints(
            output_dir, baseline, gpu_id
        )

        if best_score is None:
            log(gpu_id, "EVALUATION FAILED")
            append_result(make_fail_row(lr, epochs, gamma, alpha, "eval_fail"))
            cleanup_weights(output_dir)
            task_queue.task_done()
            continue

        # ── Save best model if new global best ──
        run_params = {"learning_rate": lr, "num_epochs": epochs,
                      "gamma": gamma, "alpha": alpha}
        is_new_best = maybe_update_best_model(best_ckpt, best_score, run_params)

        row = {
            **run_params,
            "best_checkpoint": best_ckpt,
            **best_score,
            "status": "ok",
            "timestamp": datetime.now().isoformat(),
        }
        append_result(row)

        # ── Cleanup: delete all weights, only keep eval JSONs ──
        freed = cleanup_weights(output_dir)
        log(gpu_id,
            f"Done  total_rouge={best_score['total_rouge']}/55  "
            f"(forget={best_score['forget_rate']:.4f}  "
            f"retain_rouge={best_score['retain_ratio_rouge']:.4f}  "
            f"util={best_score['utility_ratio']:.4f})"
            f"{'  ** NEW BEST **' if is_new_best else ''}"
            f"  freed {freed:.1f}GB")

        task_queue.task_done()


# ───────────────────────── Summary ──────────────────────────────

def print_summary():
    if not os.path.exists(RESULTS_CSV):
        print("No results yet.")
        return
    with open(RESULTS_CSV) as f:
        rows = list(csv.DictReader(f))
    ok_rows = [r for r in rows if r["status"] == "ok"]
    fail_rows = [r for r in rows if r["status"] != "ok"]
    if not ok_rows:
        print("No successful runs yet.")
        return
    def _get_total(r):
        return int(r.get("total_rouge") or r.get("total_em", "0"))

    def _get_retain(r):
        return float(r.get("retain_ratio_rouge") or r.get("retain_ratio_em", "0"))

    ok_rows.sort(key=lambda r: -_get_total(r))

    print(f"\n{'='*95}")
    print(f"  {'LR':>10}  {'EP':>3}  {'g':>5}  {'a':>5}  | "
          f"{'Forget':>7}  {'Ret_RG':>7}  {'Util':>7}  | "
          f"{'RG':>3}  {'TR':>3}")
    print(f"  {'─'*69}")
    for r in ok_rows:
        print(f"  {float(r['learning_rate']):>10.1e}  {r['num_epochs']:>3}  "
              f"{float(r['gamma']):>5.2f}  {float(r['alpha']):>5.1f}  | "
              f"{float(r['forget_rate']):>7.4f}  "
              f"{_get_retain(r):>7.4f}  "
              f"{float(r['utility_ratio']):>7.4f}  | "
              f"{_get_total(r):>3}  {r['total_tr']:>3}")
    print(f"{'='*95}")
    best = ok_rows[0]
    print(f"\n  BEST (ROUGE): lr={best['learning_rate']}, epochs={best['num_epochs']}, "
          f"gamma={best['gamma']}, alpha={best['alpha']}  ->  {_get_total(best)}/55 pts")

    if os.path.exists(BEST_MODEL_DIR):
        sz = dir_size_gb(BEST_MODEL_DIR)
        print(f"  Best model saved at: {BEST_MODEL_DIR}  ({sz:.1f}GB)")

    search_sz = dir_size_gb(BASE_DIR)
    print(f"  Total disk usage: {search_sz:.1f}GB / {DISK_LIMIT_GB}GB limit")
    if fail_rows:
        print(f"  Failed runs: {len(fail_rows)}")
    print()


# ───────────────────────── Main ─────────────────────────────────

def main():
    global GPUS, global_best_rouge
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--gpus", type=str, default=None,
                        help="Comma-separated GPU IDs (default: 8,9)")
    args = parser.parse_args()

    if args.summary:
        print_summary()
        return

    if args.gpus:
        GPUS = [int(g) for g in args.gpus.split(",")]

    os.makedirs(BASE_DIR, exist_ok=True)

    print(f"GPUs: {GPUS}")
    print(f"Disk limit: {DISK_LIMIT_GB}GB  |  Free: {disk_free_gb():.1f}GB")
    print("Loading baseline ...")
    baseline = load_baseline()
    print(f"  Baseline: forget_tr={baseline['forget_truth_ratio']:.4f}, "
          f"retain_rougeL_f1={baseline['retain_rougeL_f1']:.4f}, "
          f"retain_tr={baseline['retain_truth_ratio']:.4f}, "
          f"utility={baseline['model_utility']:.4f}")

    combos = list(itertools.product(*(PARAM_GRID[k] for k in PARAM_GRID)))
    completed = load_completed()
    remaining = [(lr, ep, g, a) for lr, ep, g, a in combos
                 if run_name(lr, ep, g, a) not in completed]

    # Restore global best from previous runs
    if completed:
        global_best_rouge = max(completed.values())

    total = len(combos)
    print(f"\n  Grid size      : {total}")
    print(f"  Already done   : {total - len(remaining)}")
    print(f"  Remaining      : {len(remaining)}")
    print(f"  Parallel GPUs  : {len(GPUS)}")
    print(f"  Current best   : {global_best_rouge}/55\n")

    if not remaining:
        print("All combinations evaluated!")
        print_summary()
        return

    task_q = queue.Queue()
    for idx, combo in enumerate(remaining, 1):
        task_q.put((idx, combo))

    threads = []
    for gpu_id in GPUS:
        t = threading.Thread(
            target=gpu_worker,
            args=(gpu_id, task_q, baseline, len(remaining)),
            daemon=True,
        )
        t.start()
        threads.append(t)

    for t in threads:
        t.join()

    print("\n\nSearch complete!")
    print_summary()


if __name__ == "__main__":
    main()
