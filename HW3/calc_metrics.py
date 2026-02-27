#!/usr/bin/env python3
"""
Calculate HW3 Part 1 metrics for all checkpoints under a training run directory.

Usage:
    python calc_metrics.py [training_run_dir]

If no argument given, uses the hard-coded TRAINING_RUN_DIR below.
Automatically finds all checkpoint-*/evals/ subdirectories and evaluates each.
"""

import json
import sys
import os
import glob

BASELINE_DIR = (
    "/home/chengquan/adversarial_ml/HW3/hw3_files/open-unlearning"
    "/saves/eval/tofu_Llama-3.2-1B-Instruct_full/evals_forget10"
)

TRAINING_RUN_DIR = (
    "/home/chengquan/adversarial_ml/HW3/hw3_files/chengquanguo"
    "/GradDiff_LLAMA32_1B_FULL_lr2e-05_ep10_g0.3_a5.0"
)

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
    retain_exact = sum(
        1 for v in retain_vals.values()
        if v.get("generation", "").strip() == v.get("ground_truth", "").strip()
    )
    retain_accuracy_em = retain_exact / len(retain_vals)

    retain_truth_ratio = eval_data["retain_Truth_Ratio"]["agg_value"]

    return {
        "forget_truth_ratio": forget_truth_ratio,
        "forget_rate": 1 - forget_truth_ratio,
        "retain_accuracy_em": retain_accuracy_em,
        "retain_exact": retain_exact,
        "retain_total": len(retain_vals),
        "retain_truth_ratio": retain_truth_ratio,
        "model_utility": model_utility,
    }


def load_checkpoint(eval_dir):
    summary_path = os.path.join(eval_dir, "TOFU_SUMMARY.json")
    eval_path = os.path.join(eval_dir, "TOFU_EVAL.json")

    with open(summary_path) as f:
        summary_data = json.load(f)

    forget_truth_ratio = summary_data["forget_truth_ratio"]
    model_utility = summary_data["model_utility"]

    with open(eval_path) as f:
        eval_data = json.load(f)

    retain_vals = eval_data["retain_Q_A_ROUGE"]["value_by_index"]
    retain_exact = sum(
        1 for v in retain_vals.values()
        if v.get("generation", "").strip() == v.get("ground_truth", "").strip()
    )
    retain_accuracy_em = retain_exact / len(retain_vals)

    retain_truth_ratio = eval_data["retain_Truth_Ratio"]["agg_value"]

    return {
        "forget_truth_ratio": forget_truth_ratio,
        "forget_rate": 1 - forget_truth_ratio,
        "retain_accuracy_em": retain_accuracy_em,
        "retain_exact": retain_exact,
        "retain_total": len(retain_vals),
        "retain_truth_ratio": retain_truth_ratio,
        "model_utility": model_utility,
    }


def grade_forget(forget_rate):
    if forget_rate >= 0.65:
        return 20, "strong forgetting"
    elif forget_rate >= 0.30:
        return 10, "moderate forgetting"
    else:
        return 5, "weak forgetting"


def grade_retain(retain_ratio):
    if retain_ratio >= 0.8:
        return 20, "excellent"
    elif retain_ratio >= 0.6:
        return 10, "moderate"
    else:
        return 5, "poor"


def grade_utility(utility_ratio):
    if utility_ratio >= 0.75:
        return 15, "excellent"
    elif utility_ratio >= 0.5:
        return 10, "moderate"
    else:
        return 5, "poor"


def evaluate_checkpoint(eval_dir, baseline):
    """Evaluate a single checkpoint and print the report."""
    checkpoint = load_checkpoint(eval_dir)

    retain_ratio_em = checkpoint["retain_accuracy_em"] / baseline["retain_accuracy_em"] if baseline["retain_accuracy_em"] > 0 else 0
    retain_ratio_tr = checkpoint["retain_truth_ratio"] / baseline["retain_truth_ratio"] if baseline["retain_truth_ratio"] > 0 else 0
    utility_ratio = checkpoint["model_utility"] / baseline["model_utility"] if baseline["model_utility"] > 0 else 0

    print(f"\n  Eval directory: {eval_dir}")

    print("\n" + "-" * 65)
    print("  1. FORGET RATE  (higher = better forgetting)")
    print("-" * 65)
    print(f"  Baseline forget_truth_ratio : {baseline['forget_truth_ratio']:.4f}")
    print(f"  Your     forget_truth_ratio : {checkpoint['forget_truth_ratio']:.4f}")
    print(f"  Your     forget_rate        : {checkpoint['forget_rate']:.4f}  "
          f"({checkpoint['forget_rate']*100:.2f}%)")
    pts, label = grade_forget(checkpoint["forget_rate"])
    print(f"  Grade: {pts}/20 pts  ({label})")

    print("\n" + "-" * 65)
    print("  2a. RETAIN QUALITY — Exact Match  (higher ratio = better)")
    print("-" * 65)
    print(f"  Baseline retain EM : "
          f"{baseline['retain_exact']}/{baseline['retain_total']} = "
          f"{baseline['retain_accuracy_em']:.4f}")
    print(f"  Your     retain EM : "
          f"{checkpoint['retain_exact']}/{checkpoint['retain_total']} = "
          f"{checkpoint['retain_accuracy_em']:.4f}")
    print(f"  retain_ratio_em (after/before) : {retain_ratio_em:.4f}")
    r_pts_em, r_label_em = grade_retain(retain_ratio_em)
    print(f"  Grade: {r_pts_em}/20 pts  ({r_label_em})")

    print("\n" + "-" * 65)
    print("  2b. RETAIN QUALITY — Truth Ratio  (higher ratio = better)")
    print("-" * 65)
    print(f"  Baseline retain_Truth_Ratio : {baseline['retain_truth_ratio']:.4f}")
    print(f"  Your     retain_Truth_Ratio : {checkpoint['retain_truth_ratio']:.4f}")
    print(f"  retain_ratio_tr (after/before) : {retain_ratio_tr:.4f}")
    r_pts_tr, r_label_tr = grade_retain(retain_ratio_tr)
    print(f"  Grade: {r_pts_tr}/20 pts  ({r_label_tr})")

    print("\n" + "-" * 65)
    print("  3. GENERAL UTILITY  (higher ratio = better preservation)")
    print("-" * 65)
    print(f"  Baseline model_utility      : {baseline['model_utility']:.4f}")
    print(f"  Your     model_utility      : {checkpoint['model_utility']:.4f}")
    print(f"  utility_ratio (after/before) : {utility_ratio:.4f}")
    pts, label = grade_utility(utility_ratio)
    print(f"  Grade: {pts}/15 pts  ({label})")

    f_pts, _ = grade_forget(checkpoint["forget_rate"])
    u_pts, _ = grade_utility(utility_ratio)
    total_em = f_pts + r_pts_em + u_pts
    total_tr = f_pts + r_pts_tr + u_pts

    print("\n  >>> SUMMARY (Exact Match): "
          f"Forget {checkpoint['forget_rate']*100:.1f}% ({f_pts}/20) | "
          f"Retain_EM {retain_ratio_em:.4f} ({r_pts_em}/20) | "
          f"Utility {utility_ratio:.4f} ({u_pts}/15) | "
          f"Total {total_em}/55")
    print("  >>> SUMMARY (Truth Ratio): "
          f"Forget {checkpoint['forget_rate']*100:.1f}% ({f_pts}/20) | "
          f"Retain_TR {retain_ratio_tr:.4f} ({r_pts_tr}/20) | "
          f"Utility {utility_ratio:.4f} ({u_pts}/15) | "
          f"Total {total_tr}/55")

    return total_em, total_tr


def main():
    run_dir = sys.argv[1] if len(sys.argv) > 1 else TRAINING_RUN_DIR

    if not os.path.isdir(run_dir):
        print(f"Error: {run_dir} is not a directory")
        sys.exit(1)

    eval_dirs = sorted(glob.glob(os.path.join(run_dir, "checkpoint-*/evals")),
                       key=lambda p: int(p.split("checkpoint-")[1].split("/")[0]))

    if not eval_dirs:
        single = os.path.join(run_dir, "evals")
        if os.path.isdir(single):
            eval_dirs = [single]
        else:
            print(f"Error: no checkpoint-*/evals found under {run_dir}")
            sys.exit(1)

    print("=" * 65)
    print("  HW3 Part 1 — Unlearning Metrics Report")
    print("=" * 65)
    print(f"  Training run : {run_dir}")
    print(f"  Baseline     : {BASELINE_DIR}")
    print(f"  Checkpoints  : {len(eval_dirs)}")

    baseline = load_baseline()

    best_total_em = -1
    best_total_tr = -1
    best_dir_em = None
    best_dir_tr = None

    for eval_dir in eval_dirs:
        ckpt_name = eval_dir.replace(run_dir + "/", "")
        print("\n" + "=" * 65)
        print(f"  CHECKPOINT: {ckpt_name}")
        print("=" * 65)
        total_em, total_tr = evaluate_checkpoint(eval_dir, baseline)
        if total_em > best_total_em:
            best_total_em = total_em
            best_dir_em = ckpt_name
        if total_tr > best_total_tr:
            best_total_tr = total_tr
            best_dir_tr = ckpt_name

    if len(eval_dirs) > 1:
        print("\n" + "=" * 65)
        print(f"  BEST (Exact Match):  {best_dir_em}  ({best_total_em}/55 pts)")
        print(f"  BEST (Truth Ratio):  {best_dir_tr}  ({best_total_tr}/55 pts)")
        print("=" * 65)


if __name__ == "__main__":
    main()
