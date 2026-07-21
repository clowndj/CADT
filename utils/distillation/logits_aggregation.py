import numpy as np
import torch
import torch.nn.functional as F

from sklearn.metrics import confusion_matrix

EPS = 1e-12


def flatten_params(param_dict):
    """将一个 dict 的所有参数 flatten 并 concat 成一个大向量"""
    vecs = []
    for key in sorted(param_dict.keys()):
        vecs.append(param_dict[key].ravel())
    return np.concatenate(vecs, axis=0)


import os
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

EPS = 1e-12


def softmax_numpy(x):
    x = x - np.max(x, axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def evaluate_probs_numpy(
        probs,
        publicloader,
        title,
        round_idx,
        save_csv="teacher_metrics.csv",
        save_prob_dir="teacher_probs",
        topk_list=[1, 2, 3]):

    # -------------------------------------------------
    # Prediction
    # -------------------------------------------------
    pred_top1 = np.argmax(probs, axis=1)
    pred_rank = np.argsort(-probs, axis=1)

    # -------------------------------------------------
    # Ground Truth
    # -------------------------------------------------
    y_true = []

    for _, labels in publicloader:
        y_true.append(labels.numpy())

    y_true = np.concatenate(y_true)

    print("=" * 70)
    print(f"{title}  Round {round_idx}")
    print("=" * 70)

    # -------------------------------------------------
    # Top-k Accuracy
    # -------------------------------------------------
    topk_result = {}

    print("\nTop-k Accuracy")

    for k in topk_list:

        topk_hit = np.any(
            pred_rank[:, :k] == y_true[:, None],
            axis=1
        )

        acc = topk_hit.mean()

        topk_result[k] = acc

        print(f"Top-{k}: {acc:.4f}")

    top1_acc = topk_result.get(1, np.nan)
    top2_acc = topk_result.get(2, np.nan)
    top3_acc = topk_result.get(3, np.nan)

    # -------------------------------------------------
    # Teacher Confidence
    # -------------------------------------------------
    gt_prob = probs[np.arange(len(y_true)), y_true]

    mean_gt_prob = gt_prob.mean()

    print("\nTeacher Confidence")
    print(f"Mean GT Probability : {mean_gt_prob:.4f}")

    # -------------------------------------------------
    # Mean Max Probability
    # -------------------------------------------------
    max_probs = probs.max(axis=1)

    mean_max_prob = max_probs.mean()

    print(f"Mean Max Probability: {mean_max_prob:.4f}")

    # -------------------------------------------------
    # Entropy
    # -------------------------------------------------
    entropy = -np.sum(
        probs * np.log(probs + EPS),
        axis=1
    ).mean()

    print(f"Mean Entropy        : {entropy:.4f}")

    # -------------------------------------------------
    # Per-class Accuracy
    # -------------------------------------------------
    cm = confusion_matrix(y_true, pred_top1)

    per_class_acc = cm.diagonal() / (cm.sum(axis=1) + EPS)

    macro_acc = per_class_acc.mean()

    print("\nPer-class Accuracy")

    for i, acc in enumerate(per_class_acc):
        print(f"Class {i:2d}: {acc:.4f}")

    print(f"\nMacro Accuracy      : {macro_acc:.4f}")

    # -------------------------------------------------
    # Confusion Matrix
    # -------------------------------------------------
    print("\nConfusion Matrix")

    for i in range(cm.shape[0]):

        row = ""

        for j in range(cm.shape[1]):

            if i == j:
                row += f"\033[1m{cm[i, j]:5d}\033[0m "
            else:
                row += f"{cm[i, j]:5d} "

        print(row)

    print("=" * 70)

    # =================================================
    # Save metrics to CSV
    # =================================================

    record = {
        "round": round_idx,
        "teacher": title,
        "top1_acc": top1_acc,
        "top2_acc": top2_acc,
        "top3_acc": top3_acc,
        "mean_gt_prob": mean_gt_prob,
        "mean_max_prob": mean_max_prob,
        "entropy": entropy,
        "macro_acc": macro_acc
    }

    df = pd.DataFrame([record])

    if os.path.exists(save_csv):
        df.to_csv(
            save_csv,
            mode="a",
            header=False,
            index=False
        )
    else:
        df.to_csv(
            save_csv,
            index=False
        )

    # =================================================
    # Save probabilities
    # =================================================

    os.makedirs(save_prob_dir, exist_ok=True)

    np.savez(
        os.path.join(
            save_prob_dir,
            f"{title}_round_{round_idx}.npz"
        ),
        probs=probs,
        y_true=y_true
    )


def aggregate_logits_dispersion(logit_list, num_samples_list):
    """
    logit_list: List[np.ndarray], 每个元素 shape = (N, C)
    num_samples_list: List[int], 每个客户端训练样本数量

    返回：
        avg_logits: np.ndarray, shape = (N, C)
    """

    logits_np = np.stack(logit_list, axis=0)  # (M, N, C)

    # sample-wise dispersion (std over class dim)
    conf = logits_np.std(axis=2)  # (M, N)

    # 原始 dispersion 权重
    disp_weights = conf / (conf.sum(axis=0, keepdims=True) + EPS)  # (M, N)

    # 样本数量权重
    sample_weights = np.array(num_samples_list)[:, None]  # (M, 1)

    # combine weights: dispersion * sample size
    combined_weights = disp_weights * sample_weights  # (M, N)
    combined_weights = combined_weights / (
        combined_weights.sum(axis=0, keepdims=True) + EPS
    )

    # weighted aggregation
    avg_logits = (logits_np * combined_weights[:, :, None]).sum(axis=0)  # (N, C)

    return avg_logits


def aggregate_logits(logit_list, num_samples_list):
    """
    logit_list: List[np.ndarray], 每个元素 shape = (N, C)
    num_samples_list: List[int], 每个客户端训练样本数量

    返回：
        avg_logits: np.ndarray, shape = (N, C)
    """

    logits_np = np.stack(logit_list, axis=0)  # (M, N, C)

    # 最普通平均
    avg_logits = logits_np.mean(axis=0)  # (N, C)

    return avg_logits