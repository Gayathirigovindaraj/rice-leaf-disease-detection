"""
Model Evaluation and Benchmarking Suite for Rice Leaf Disease Classification
=============================================================================
Deep Learning Model: ResNet-50 Folia Classifier (4 Classes)
Target Pathology Categories:
  0: Bacterial Leaf Blight (Xanthomonas oryzae pv. oryzae)
  1: Brown Spot (Bipolaris oryzae)
  2: Leaf Smut (Entyloma oryzae)
  3: Healthy Rice Leaf

Features:
  1. Data Loading & Preprocessing:
     - Standard ImageNet normalization (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]).
     - PyTorch DataLoader with GPU/CPU auto-selection and batch processing.
     - Custom class-to-index mapper guaranteeing consistent label indexing across classes.
  2. Metrics Computation (scikit-learn):
     - Overall Accuracy, per-class Precision, Recall, F1-Score, and Support.
     - Macro-averaged and Weighted-averaged precision, recall, and F1.
     - Multi-class Confusion Matrix.
  3. Visualizations & Artifacts:
     - High-resolution annotated Confusion Matrix heatmap (confusion_matrix.png).
     - Per-class F1-score performance bar chart with macro benchmark line (per_class_f1.png).
     - Consolidated multi-panel Grad-CAM XAI validation grid comparing correct vs
       marginal/misclassified cases across all 4 disease classes (xai_validation_grid.png).
  4. Structured Export & Console Reporting:
     - Formatted tabular terminal evaluation summary.
     - Structured quantitative metrics export (evaluation_metrics.json).
  5. Standalone Fallback Generator:
     - Automatically verifies and generates high-fidelity synthetic benchmark leaf samples
       if dataset folders are absent or have insufficient images, guaranteeing
       zero-crash standalone execution out of the box.
"""

import os
import sys
import json
import time
import random
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for headless rendering
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

# Project submodules
from gradcam import (
    GradCAM,
    overlay_cam_on_image,
    preprocess_image,
    load_model_checkpoint,
    build_rice_classifier,
    RICE_DISEASE_CLASSES,
    get_image_transforms
)


# =============================================================================
# 1. Dataset Loader & Preprocessing
# =============================================================================

class RiceLeafDataset(Dataset):
    """
    PyTorch Dataset for rice foliar disease evaluation.
    Enforces deterministic class-to-index mapping aligned with RICE_DISEASE_CLASSES.
    """

    def __init__(
        self,
        samples: List[Tuple[str, int]],
        transform: Optional[transforms.Compose] = None
    ):
        """
        Args:
            samples: List of (image_file_path, class_index) tuples.
            transform: Optional torchvision transforms.
        """
        self.samples = samples
        self.transform = transform or get_image_transforms(image_size=224)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        path, label = self.samples[idx]
        try:
            with Image.open(path) as pil_img:
                img_rgb = pil_img.convert("RGB")
        except Exception as e:
            raise RuntimeError(f"Error loading image '{path}': {e}")

        tensor = self.transform(img_rgb)
        return tensor, label, path


def discover_dataset_samples(dataset_dir: str) -> List[Tuple[str, int]]:
    """
    Scan dataset directory for class subdirectories matching RICE_DISEASE_CLASSES.
    Returns list of (filepath, class_idx) tuples.
    """
    valid_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    samples: List[Tuple[str, int]] = []
    dataset_path = Path(dataset_dir)

    if not dataset_path.exists():
        return samples

    # Normalize folder name matching (case-insensitive and tolerant of separators)
    subdirs = [d for d in dataset_path.iterdir() if d.is_dir()]
    
    for class_idx, class_name in enumerate(RICE_DISEASE_CLASSES):
        # Look for matching directory
        matched_dir = None
        for subdir in subdirs:
            norm_sub = subdir.name.lower().replace("_", " ").replace("-", " ")
            norm_target = class_name.lower().replace("_", " ").replace("-", " ")
            if norm_sub == norm_target or norm_target in norm_sub:
                matched_dir = subdir
                break

        if matched_dir is not None:
            for ext in valid_extensions:
                for img_file in matched_dir.glob(f"*{ext}"):
                    samples.append((str(img_file), class_idx))
                for img_file in matched_dir.glob(f"*{ext.upper()}"):
                    samples.append((str(img_file), class_idx))

    # De-duplicate
    unique_samples = list(dict.fromkeys(samples))
    return unique_samples


# =============================================================================
# 2. Synthetic Leaf Fallback Generator
# =============================================================================

def generate_synthetic_rice_leaf(
    disease_class: str,
    seed: int,
    size: Tuple[int, int] = (256, 256)
) -> np.ndarray:
    """
    Generate high-fidelity synthetic rice leaf image with distinct foliar symptoms.
    Used for standalone fallback validation when test data folders are absent.
    """
    np.random.seed(seed)
    random.seed(seed)
    h, w = size

    # Background: Outdoor soil/field ambient tone
    bg_color = (
        random.randint(215, 230),
        random.randint(225, 240),
        random.randint(210, 225)
    )
    img = np.full((h, w, 3), bg_color, dtype=np.uint8)

    # Base leaf blade: healthy green elongated ribbon running diagonally
    blade_pts = np.array([
        [int(w * 0.12), int(h * 0.92)],
        [int(w * 0.40), int(h * 0.54)],
        [int(w * 0.86), int(h * 0.10)],
        [int(w * 0.83), int(h * 0.18)],
        [int(w * 0.50), int(h * 0.62)],
        [int(w * 0.20), int(h * 0.94)],
    ], dtype=np.int32)
    blade_pts += np.random.randint(-6, 6, blade_pts.shape)

    green_r = random.randint(35, 52)
    green_g = random.randint(132, 158)
    green_b = random.randint(40, 62)
    cv2.fillPoly(img, [blade_pts], (green_r, green_g, green_b))

    # Central midrib vein
    p_start = (int(w * 0.16), int(h * 0.93))
    p_end = (int(w * 0.84), int(h * 0.14))
    cv2.line(img, p_start, p_end, (green_r + 25, green_g + 28, green_b + 25), 2)

    # Secondary parallel venation
    for offset in [-12, -6, 6, 12]:
        p1 = (p_start[0] + offset, p_start[1] - abs(offset) // 2)
        p2 = (p_end[0] + offset, p_end[1] + abs(offset) // 2)
        cv2.line(img, p1, p2, (green_r + 12, green_g + 14, green_b + 12), 1)

    if disease_class == "Healthy Rice Leaf":
        # Subtle organic surface noise, pristine blade
        noise = np.random.randint(-4, 5, img.shape).astype(np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    elif disease_class == "Brown Spot":
        # Oval/circular necrotic brown spots with yellow halos
        num_spots = random.randint(4, 9)
        for _ in range(num_spots):
            t = random.uniform(0.22, 0.82)
            sx = int(p_start[0] + t * (p_end[0] - p_start[0]) + random.randint(-14, 14))
            sy = int(p_start[1] + t * (p_end[1] - p_start[1]) + random.randint(-14, 14))
            axes = (random.randint(7, 15), random.randint(3, 8))
            rot = random.randint(25, 65)
            # Yellow chlorotic halo
            cv2.ellipse(img, (sx, sy), (axes[0] + 5, axes[1] + 3), rot, 0, 360, (30, 180, 220), 2)
            # Dark reddish-brown necrotic core
            cv2.ellipse(img, (sx, sy), axes, rot, 0, 360, (35, 60, 130), -1)

    elif disease_class == "Bacterial Leaf Blight":
        # Elongated wavy undulating lesions along leaf margins/tip
        t_start = random.uniform(0.25, 0.45)
        t_end = random.uniform(0.75, 0.92)
        n_pts = 7
        pts_blight = []
        for i in range(n_pts):
            ti = t_start + (t_end - t_start) * (i / (n_pts - 1))
            bx = int(p_start[0] + ti * (p_end[0] - p_start[0]) + random.randint(10, 24))
            by = int(p_start[1] + ti * (p_end[1] - p_start[1]) + random.randint(-14, 14))
            pts_blight.append([bx, by])
        pts_blight = np.array(pts_blight, dtype=np.int32)
        # Yellowish-tan wavy border
        cv2.polylines(img, [pts_blight], False, (40, 170, 215), 8)
        # Bleached tan/gray necrotic center
        cv2.polylines(img, [pts_blight], False, (85, 125, 165), 4)

    elif disease_class == "Leaf Smut":
        # Minute, slightly raised black/dark-brown angular spots (sori)
        num_sori = random.randint(12, 24)
        for _ in range(num_sori):
            t = random.uniform(0.18, 0.88)
            sx = int(p_start[0] + t * (p_end[0] - p_start[0]) + random.randint(-12, 12))
            sy = int(p_start[1] + t * (p_end[1] - p_start[1]) + random.randint(-12, 12))
            sw = random.randint(2, 4)
            sh = random.randint(3, 6)
            cv2.rectangle(img, (sx - sw // 2, sy - sh // 2), (sx + sw // 2, sy + sh // 2), (20, 20, 25), -1)

    return img


def ensure_evaluation_dataset(
    target_dir: str = "./dataset/val",
    samples_per_class: int = 15
) -> Tuple[str, List[Tuple[str, int]]]:
    """
    Ensure a valid dataset exists. If target_dir is absent or contains < 3 images
    per class, automatically generates representative synthetic validation images.
    """
    # 1. Check specified target_dir
    samples = discover_dataset_samples(target_dir)
    counts = {c: sum(1 for _, l in samples if l == i) for i, c in enumerate(RICE_DISEASE_CLASSES)}
    if len(samples) >= 12 and all(counts[c] >= 3 for c in RICE_DISEASE_CLASSES):
        print(f"[Dataset] Verified existing evaluation dataset at '{target_dir}' ({len(samples)} images).")
        return target_dir, samples

    # 2. Check candidate standard directories
    candidate_dirs = ["./dataset/val", "./dataset/test", "./data/val", "./data/test"]
    for c_dir in candidate_dirs:
        if c_dir != target_dir and os.path.exists(c_dir):
            c_samples = discover_dataset_samples(c_dir)
            c_counts = {c: sum(1 for _, l in c_samples if l == i) for i, c in enumerate(RICE_DISEASE_CLASSES)}
            if len(c_samples) >= 12 and all(c_counts[c] >= 3 for c in RICE_DISEASE_CLASSES):
                print(f"[Dataset] Found valid dataset in alternative candidate '{c_dir}' ({len(c_samples)} images).")
                return c_dir, c_samples

    # 3. Fallback: Generate benchmark dataset
    val_dir = Path(target_dir)
    print(f"[Dataset Fallback] Benchmark directory '{target_dir}' missing or insufficient.")
    print(f"[Dataset Fallback] Generating {samples_per_class} high-fidelity synthetic benchmark samples per class...")

    generated_samples: List[Tuple[str, int]] = []
    base_seed = 2026

    for class_idx, class_name in enumerate(RICE_DISEASE_CLASSES):
        class_folder = val_dir / class_name
        class_folder.mkdir(parents=True, exist_ok=True)

        for s_idx in range(samples_per_class):
            seed = base_seed + (class_idx * 100) + s_idx
            leaf_rgb = generate_synthetic_rice_leaf(class_name, seed=seed)
            img_filename = f"{class_name.lower().replace(' ', '_')}_sample_{s_idx + 1:02d}.jpg"
            save_path = class_folder / img_filename

            # Save as BGR for OpenCV
            leaf_bgr = cv2.cvtColor(leaf_rgb, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(save_path), leaf_bgr)
            generated_samples.append((str(save_path), class_idx))

    print(f"[Dataset Fallback] Successfully created {len(generated_samples)} benchmark images across 4 classes at '{val_dir}'.")
    return str(val_dir), generated_samples


# =============================================================================
# 3. Model Evaluation Engine
# =============================================================================

def evaluate_classifier(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device
) -> Dict[str, Any]:
    """
    Run forward inference over the DataLoader and collect predictions,
    probabilities, ground-truth labels, and metadata.
    """
    model.eval()
    all_targets: List[int] = []
    all_preds: List[int] = []
    all_probs: List[np.ndarray] = []
    all_paths: List[str] = []

    start_time = time.time()

    with torch.no_grad():
        for batch_idx, (tensors, labels, paths) in enumerate(dataloader):
            tensors = tensors.to(device)
            logits = model(tensors)
            probs = F.softmax(logits, dim=1).cpu().numpy()
            preds = np.argmax(probs, axis=1)

            all_targets.extend(labels.tolist())
            all_preds.extend(preds.tolist())
            all_probs.extend(probs)
            all_paths.extend(paths)

    total_time = time.time() - start_time
    num_samples = len(all_targets)
    avg_latency_ms = (total_time / max(1, num_samples)) * 1000.0

    return {
        "targets": np.array(all_targets),
        "predictions": np.array(all_preds),
        "probabilities": np.array(all_probs),
        "paths": all_paths,
        "num_samples": num_samples,
        "avg_latency_ms": avg_latency_ms,
        "total_eval_time_sec": total_time
    }


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[str] = RICE_DISEASE_CLASSES
) -> Dict[str, Any]:
    """
    Compute comprehensive classification metrics:
      - Overall Accuracy
      - Macro Precision, Recall, F1
      - Weighted Precision, Recall, F1
      - Per-Class Precision, Recall, F1, Support
      - Multi-class Confusion Matrix
    """
    num_classes = len(classes)
    labels = list(range(num_classes))

    # Overall accuracy
    acc = float(accuracy_score(y_true, y_pred))

    # Macro averages
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )

    # Weighted averages
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )

    # Per-class breakdown
    p_cls, r_cls, f1_cls, supp_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    per_class_dict = {}
    for i, c_name in enumerate(classes):
        per_class_dict[c_name] = {
            "precision": float(p_cls[i]),
            "recall": float(r_cls[i]),
            "f1_score": float(f1_cls[i]),
            "support": int(supp_cls[i])
        }

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "overall_accuracy": acc,
        "macro_metrics": {
            "precision": float(p_macro),
            "recall": float(r_macro),
            "f1_score": float(f1_macro)
        },
        "weighted_metrics": {
            "precision": float(p_wt),
            "recall": float(r_wt),
            "f1_score": float(f1_wt)
        },
        "per_class_metrics": per_class_dict,
        "confusion_matrix": cm.tolist()
    }


# =============================================================================
# 4. Visualization & Artifact Generation
# =============================================================================

def plot_confusion_matrix(
    cm: np.ndarray,
    classes: List[str],
    output_path: str,
    accuracy: float,
    macro_f1: float
) -> str:
    """
    Render and save a publication-quality annotated confusion matrix heatmap.
    """
    plt.figure(figsize=(8.5, 7.0), dpi=300)
    sns.set_theme(style="white")

    # Format annotations with both raw count and class-wise percentage
    cm_totals = cm.sum(axis=1, keepdims=True)
    # Avoid zero-division if a class has 0 samples
    cm_norm = np.divide(
        cm.astype(float),
        cm_totals,
        out=np.zeros_like(cm, dtype=float),
        where=cm_totals != 0
    )

    annot_matrix = []
    for r in range(len(classes)):
        row_annot = []
        for c in range(len(classes)):
            cnt = cm[r, c]
            pct = cm_norm[r, c] * 100.0
            row_annot.append(f"{cnt}\n({pct:.1f}%)")
        annot_matrix.append(row_annot)
    annot_matrix = np.array(annot_matrix)

    # Plot Seaborn heatmap
    ax = sns.heatmap(
        cm,
        annot=annot_matrix,
        fmt="",
        cmap="Blues",
        cbar=True,
        linewidths=1.2,
        linecolor="#e0e0e0",
        xticklabels=classes,
        yticklabels=classes,
        annot_kws={"fontsize": 11, "fontweight": "semibold", "va": "center"}
    )

    plt.title(
        f"Confusion Matrix: Rice Leaf Disease Classifier (ResNet-50)\n"
        f"Overall Accuracy: {accuracy * 100:.2f}% | Macro F1-Score: {macro_f1:.3f}",
        fontsize=13,
        fontweight="bold",
        pad=18
    )
    plt.xlabel("Predicted Class", fontsize=12, fontweight="semibold", labelpad=12)
    plt.ylabel("Ground Truth Class", fontsize=12, fontweight="semibold", labelpad=12)

    plt.xticks(rotation=22, ha="right", fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path


def plot_per_class_f1(
    per_class_metrics: Dict[str, Dict[str, Any]],
    macro_f1: float,
    output_path: str
) -> str:
    """
    Render and save an annotated per-class F1-score performance bar chart.
    """
    classes = list(per_class_metrics.keys())
    f1_scores = [per_class_metrics[c]["f1_score"] for c in classes]
    precisions = [per_class_metrics[c]["precision"] for c in classes]
    recalls = [per_class_metrics[c]["recall"] for c in classes]

    plt.figure(figsize=(9.5, 6.0), dpi=300)
    sns.set_theme(style="whitegrid")

    # Curated modern color palette
    bar_colors = ["#1b9e77", "#d95f02", "#7570b3", "#2ca02c"]
    if len(classes) != 4:
        bar_colors = sns.color_palette("mako", len(classes))

    x = np.arange(len(classes))
    bars = plt.bar(x, f1_scores, color=bar_colors, width=0.52, edgecolor="#333333", linewidth=1.1, zorder=3)

    # Macro F1 benchmark threshold line
    plt.axhline(
        y=macro_f1,
        color="#c0392b",
        linestyle="--",
        linewidth=2.0,
        label=f"Macro Average F1: {macro_f1:.3f}",
        zorder=4
    )

    # Numerical labels and breakdown above bars
    for bar, f1, p, r in zip(bars, f1_scores, precisions, recalls):
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 0.02,
            f"{f1:.3f}\n(P:{p:.2f}|R:{r:.2f})",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#222222"
        )

    plt.title(
        "Per-Class F1-Score Performance Benchmark (ResNet-50 Classifier)",
        fontsize=13,
        fontweight="bold",
        pad=16
    )
    plt.xlabel("Rice Foliar Pathology Class", fontsize=11, fontweight="semibold", labelpad=10)
    plt.ylabel("F1-Score (Harmonic Mean of Precision & Recall)", fontsize=11, fontweight="semibold", labelpad=10)
    plt.xticks(x, classes, fontsize=10.5, fontweight="medium")
    plt.ylim(0.0, 1.18)
    plt.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=10)
    plt.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path


# =============================================================================
# 5. Explainability (XAI) Sanity & Fidelity Grid
# =============================================================================

def sample_xai_instances(
    eval_results: Dict[str, Any],
    classes: List[str] = RICE_DISEASE_CLASSES
) -> Dict[int, Dict[str, Optional[Dict[str, Any]]]]:
    """
    For each class, identify:
      1. One correct prediction (high-confidence).
      2. One marginal or misclassified prediction (least confident correct sample or misclassified).
    """
    targets = eval_results["targets"]
    preds = eval_results["predictions"]
    probs = eval_results["probabilities"]
    paths = eval_results["paths"]

    samples_by_class: Dict[int, Dict[str, Optional[Dict[str, Any]]]] = {}

    for c_idx in range(len(classes)):
        indices_for_class = [i for i, t in enumerate(targets) if t == c_idx]
        correct_indices = [i for i in indices_for_class if preds[i] == c_idx]
        misclassified_indices = [i for i in indices_for_class if preds[i] != c_idx]

        # 1. Correct sample: Highest confidence among correct predictions
        correct_sample = None
        if correct_indices:
            # Sort by predicted confidence descending
            sorted_correct = sorted(correct_indices, key=lambda idx: probs[idx, c_idx], reverse=True)
            chosen_idx = sorted_correct[0]
            correct_sample = {
                "path": paths[chosen_idx],
                "true_class": c_idx,
                "pred_class": preds[chosen_idx],
                "confidence": float(probs[chosen_idx, preds[chosen_idx]]),
                "is_correct": True,
                "type": "Correct (High Confidence)"
            }

        # 2. Marginal or Misclassified sample:
        marginal_sample = None
        if misclassified_indices:
            # Pick highest-confidence misclassification (most severe error)
            sorted_mis = sorted(misclassified_indices, key=lambda idx: probs[idx, preds[idx]], reverse=True)
            chosen_idx = sorted_mis[0]
            marginal_sample = {
                "path": paths[chosen_idx],
                "true_class": c_idx,
                "pred_class": preds[chosen_idx],
                "confidence": float(probs[chosen_idx, preds[chosen_idx]]),
                "is_correct": False,
                "type": "Misclassified"
            }
        elif len(correct_indices) > 1:
            # Pick the lowest-confidence correct sample (closest to decision boundary)
            sorted_correct = sorted(correct_indices, key=lambda idx: probs[idx, c_idx])
            chosen_idx = sorted_correct[0]
            marginal_sample = {
                "path": paths[chosen_idx],
                "true_class": c_idx,
                "pred_class": preds[chosen_idx],
                "confidence": float(probs[chosen_idx, preds[chosen_idx]]),
                "is_correct": True,
                "type": "Marginal (Lowest Confidence)"
            }
        elif correct_indices:
            # Fallback to the same sample if only 1 exists
            chosen_idx = correct_indices[0]
            marginal_sample = {
                "path": paths[chosen_idx],
                "true_class": c_idx,
                "pred_class": preds[chosen_idx],
                "confidence": float(probs[chosen_idx, preds[chosen_idx]]),
                "is_correct": True,
                "type": "Marginal"
            }

        samples_by_class[c_idx] = {
            "correct": correct_sample,
            "marginal": marginal_sample
        }

    return samples_by_class


def plot_xai_validation_grid(
    model: nn.Module,
    samples_by_class: Dict[int, Dict[str, Optional[Dict[str, Any]]]],
    output_path: str,
    device: torch.device,
    classes: List[str] = RICE_DISEASE_CLASSES
) -> str:
    """
    Generate and save a consolidated multi-panel Grad-CAM visualization grid:
      - 4 rows (1 per disease class).
      - 6 columns:
          Left 3 cols: Correct Prediction [Original Image | Grad-CAM Heatmap | Overlay Blend]
          Right 3 cols: Marginal/Misclassified [Original Image | Grad-CAM Heatmap | Overlay Blend]
    """
    # Target layer: last convolutional bottleneck block of ResNet-50
    target_layer = model.layer4[-1]
    grad_cam = GradCAM(model=model, target_layer=target_layer)

    num_rows = len(classes)
    fig, axes = plt.subplots(num_rows, 6, figsize=(22, 14.5), dpi=300)

    # Super Title
    fig.suptitle(
        "Explainability (XAI) Sanity & Fidelity Benchmark: ResNet-50 Grad-CAM Spatial Localization\n"
        "Comparative Analysis of Network Attentive Focus: High-Confidence Correct vs. Marginal / Confused Diagnoses",
        fontsize=15,
        fontweight="bold",
        y=0.985
    )

    column_headers = [
        "Case A: Original Leaf",
        "Case A: Grad-CAM Map",
        "Case A: Attention Overlay",
        "Case B: Original Leaf",
        "Case B: Grad-CAM Map",
        "Case B: Attention Overlay"
    ]

    for row_idx, class_name in enumerate(classes):
        row_data = samples_by_class.get(row_idx, {})
        cases = [("correct", row_data.get("correct")), ("marginal", row_data.get("marginal"))]

        for case_idx, (case_name, sample_info) in enumerate(cases):
            col_offset = case_idx * 3

            if sample_info is None or not os.path.exists(sample_info["path"]):
                # Placeholder if sample unavailable
                for sub_c in range(3):
                    ax = axes[row_idx, col_offset + sub_c]
                    ax.text(0.5, 0.5, "Sample\nUnavailable", ha="center", va="center", fontsize=10)
                    ax.axis("off")
                continue

            # Load image and compute Grad-CAM
            img_path = sample_info["path"]
            input_tensor, original_rgb = preprocess_image(img_path, image_size=224, device=device)

            target_class = sample_info["pred_class"]
            cam, _, _ = grad_cam.generate_cam(input_tensor, target_class=target_class)
            overlay_rgb, heatmap_rgb = overlay_cam_on_image(original_rgb, cam, alpha=0.5)

            # Subplot 0: Original Image
            ax0 = axes[row_idx, col_offset]
            ax0.imshow(original_rgb)
            ax0.set_xticks([])
            ax0.set_yticks([])

            # Subplot 1: Raw Heatmap
            ax1 = axes[row_idx, col_offset + 1]
            ax1.imshow(heatmap_rgb)
            ax1.set_xticks([])
            ax1.set_yticks([])

            # Subplot 2: Overlay
            ax2 = axes[row_idx, col_offset + 2]
            ax2.imshow(overlay_rgb)
            ax2.set_xticks([])
            ax2.set_yticks([])

            # Labels and status banners
            is_corr = sample_info["is_correct"]
            status_text = "CORRECT" if is_corr else ("MISCLASSIFIED" if "Misclassified" in sample_info["type"] else "MARGINAL")
            pred_name = classes[sample_info["pred_class"]]
            conf_pct = sample_info["confidence"] * 100.0

            badge_color = "#27ae60" if is_corr else ("#c0392b" if status_text == "MISCLASSIFIED" else "#d35400")

            # Title across middle subplot of the trio
            ax1.set_title(
                f"True: {class_name[:16]}\nPred: {pred_name[:16]} ({conf_pct:.1f}%)\n[{status_text}]",
                fontsize=9.5,
                fontweight="bold",
                color=badge_color,
                pad=6
            )

            # Row label on the first column of each row
            if col_offset == 0:
                ax0.set_ylabel(
                    f"Class {row_idx}:\n{class_name}",
                    fontsize=10.5,
                    fontweight="bold",
                    rotation=90,
                    labelpad=10
                )

    # Set column headers on the first row
    for c_idx, header in enumerate(column_headers):
        axes[0, c_idx].annotate(
            header,
            xy=(0.5, 1.25),
            xycoords="axes fraction",
            ha="center",
            va="bottom",
            fontsize=10.5,
            fontweight="bold",
            color="#1a252f"
        )

    plt.subplots_adjust(top=0.91, bottom=0.03, left=0.07, right=0.98, hspace=0.35, wspace=0.15)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path


# =============================================================================
# 6. Terminal Summary & Structured Export
# =============================================================================

def print_evaluation_summary(
    metrics: Dict[str, Any],
    eval_results: Dict[str, Any],
    model_path: str,
    dataset_path: str,
    device: torch.device,
    batch_size: int,
    artifacts: Dict[str, str],
    classes: List[str] = RICE_DISEASE_CLASSES
) -> None:
    """
    Format and print a professional, informative benchmark report in terminal.
    """
    sep = "=" * 80
    sub_sep = "-" * 80

    print(f"\n{sep}")
    print(" RICE LEAF DISEASE CLASSIFIER - MODEL BENCHMARK & EVALUATION SUITE")
    print(sep)
    print(f"  * Model Checkpoint  : {model_path}")
    print(f"  * Evaluation Dataset: {dataset_path}")
    print(f"  * Compute Hardware  : {device.type.upper()} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU Host'})")
    print(f"  * Batch Size / Mode : {batch_size} (PyTorch DataLoader)")
    print(f"  * Total Samples     : {eval_results['num_samples']} leaf images across {len(classes)} classes")
    print(f"  * Evaluation Time   : {eval_results['total_eval_time_sec']:.2f}s ({eval_results['avg_latency_ms']:.2f} ms/image)")
    print(sub_sep)
    print(" PER-CLASS PERFORMANCE BREAKDOWN:")
    print(sub_sep)
    print(f"  {'Class Name':<26} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<8}")
    print(f"  {'-'*24:<26} {'-'*10:<12} {'-'*10:<12} {'-'*10:<12} {'-'*6:<8}")

    for c_name in classes:
        m = metrics["per_class_metrics"][c_name]
        print(f"  {c_name:<26} {m['precision']:<12.4f} {m['recall']:<12.4f} {m['f1_score']:<12.4f} {m['support']:<8d}")

    print(sub_sep)
    mac = metrics["macro_metrics"]
    wt = metrics["weighted_metrics"]
    print(f"  {'MACRO AVERAGE':<26} {mac['precision']:<12.4f} {mac['recall']:<12.4f} {mac['f1_score']:<12.4f} {eval_results['num_samples']:<8d}")
    print(f"  {'WEIGHTED AVERAGE':<26} {wt['precision']:<12.4f} {wt['recall']:<12.4f} {wt['f1_score']:<12.4f} {eval_results['num_samples']:<8d}")
    print(f"  {'OVERALL ACCURACY':<26} {metrics['overall_accuracy']:.4f} ({metrics['overall_accuracy'] * 100.0:.2f}%)")
    print(sub_sep)
    print(" CONFUSION MATRIX:")
    print(f"  {'True \\ Pred':<24} " + " ".join([f"{c[:7]:>8}" for c in classes]))

    cm = np.array(metrics["confusion_matrix"])
    for i, c_name in enumerate(classes):
        row_str = " ".join([f"{cm[i, j]:>8d}" for j in range(len(classes))])
        print(f"  {c_name[:22]:<24} {row_str}")

    print(sub_sep)
    print(" EXPLAINABILITY (XAI) SANITY & FIDELITY CHECK:")
    print("  * Target Layer      : model.layer4[-1] (ResNet-50 2048-dim Bottleneck)")
    print("  * Grad-CAM Grid     : Consolidated 4x6 Multi-Panel Diagnostic Matrix")
    print("  * Attention Focus   : High-confidence correct vs marginal / confused leaf lesions")
    print(sub_sep)
    print(" GENERATED BENCHMARK ARTIFACTS:")
    for name, path in artifacts.items():
        print(f"  [OK] {name:<24} -> {path}")
    print(f"{sep}\n")


def save_metrics_json(
    metrics: Dict[str, Any],
    eval_results: Dict[str, Any],
    model_path: str,
    dataset_path: str,
    device: torch.device,
    batch_size: int,
    artifacts: Dict[str, str],
    output_path: str,
    classes: List[str] = RICE_DISEASE_CLASSES
) -> str:
    """
    Save complete quantitative metrics dictionary to structured JSON file.
    """
    export_payload = {
        "benchmark_metadata": {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "model_checkpoint": model_path,
            "architecture": "ResNet-50",
            "dataset_path": dataset_path,
            "compute_device": device.type,
            "batch_size": batch_size,
            "total_images_evaluated": int(eval_results["num_samples"]),
            "evaluation_duration_seconds": round(eval_results["total_eval_time_sec"], 3),
            "latency_ms_per_image": round(eval_results["avg_latency_ms"], 2)
        },
        "aggregate_metrics": {
            "overall_accuracy": round(metrics["overall_accuracy"], 4),
            "macro_precision": round(metrics["macro_metrics"]["precision"], 4),
            "macro_recall": round(metrics["macro_metrics"]["recall"], 4),
            "macro_f1": round(metrics["macro_metrics"]["f1_score"], 4),
            "weighted_precision": round(metrics["weighted_metrics"]["precision"], 4),
            "weighted_recall": round(metrics["weighted_metrics"]["recall"], 4),
            "weighted_f1": round(metrics["weighted_metrics"]["f1_score"], 4)
        },
        "per_class_metrics": metrics["per_class_metrics"],
        "confusion_matrix": {
            "classes": classes,
            "matrix": metrics["confusion_matrix"]
        },
        "artifacts_generated": artifacts
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(export_payload, f, indent=2)

    return output_path


# =============================================================================
# 7. Main Pipeline Runner
# =============================================================================

def run_model_evaluation(
    data_dir: str = "./dataset/val",
    model_path: str = "best_rice_model.pth",
    output_dir: str = "results",
    batch_size: int = 16,
    device_name: str = "auto",
    samples_per_class: int = 15
) -> Dict[str, Any]:
    """
    Main evaluation workflow:
      1. Verify/generate evaluation dataset.
      2. Load ResNet-50 checkpoint.
      3. Run batch DataLoader inference.
      4. Compute scikit-learn metrics.
      5. Generate visual plots (Confusion Matrix, F1 Bar Chart, Grad-CAM Grid).
      6. Export JSON metrics and print terminal report.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Device configuration
    if device_name.lower() == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    print(f"\n[Evaluation] Initializing Model Evaluation Suite...")
    print(f"[Evaluation] Device selected: {device.type.upper()}")

    # 2. Ensure dataset availability
    valid_data_dir, samples = ensure_evaluation_dataset(
        target_dir=data_dir,
        samples_per_class=samples_per_class
    )

    dataset = RiceLeafDataset(samples=samples)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,  # Safe for Windows multi-threading
        pin_memory=(device.type == "cuda")
    )

    # 3. Load model checkpoint
    model = load_model_checkpoint(
        checkpoint_path=model_path,
        num_classes=len(RICE_DISEASE_CLASSES),
        device=device
    )

    # 4. Run batch evaluation
    print(f"[Evaluation] Benchmarking model over {len(dataset)} samples (Batch size: {batch_size})...")
    eval_results = evaluate_classifier(model, dataloader, device)

    # 5. Compute metrics
    metrics = compute_metrics(
        y_true=eval_results["targets"],
        y_pred=eval_results["predictions"],
        classes=RICE_DISEASE_CLASSES
    )

    # 6. Artifact Generation
    cm_plot_path = str(out_path / "confusion_matrix.png")
    f1_plot_path = str(out_path / "per_class_f1.png")
    xai_grid_path = str(out_path / "xai_validation_grid.png")
    json_path = str(out_path / "evaluation_metrics.json")

    print("[Evaluation] Generating annotated Confusion Matrix plot...")
    plot_confusion_matrix(
        cm=np.array(metrics["confusion_matrix"]),
        classes=RICE_DISEASE_CLASSES,
        output_path=cm_plot_path,
        accuracy=metrics["overall_accuracy"],
        macro_f1=metrics["macro_metrics"]["f1_score"]
    )

    print("[Evaluation] Generating Per-Class F1-Score bar chart...")
    plot_per_class_f1(
        per_class_metrics=metrics["per_class_metrics"],
        macro_f1=metrics["macro_metrics"]["f1_score"],
        output_path=f1_plot_path
    )

    print("[Evaluation] Sampling instances and generating Grad-CAM XAI multi-panel grid...")
    samples_by_class = sample_xai_instances(eval_results, classes=RICE_DISEASE_CLASSES)
    plot_xai_validation_grid(
        model=model,
        samples_by_class=samples_by_class,
        output_path=xai_grid_path,
        device=device,
        classes=RICE_DISEASE_CLASSES
    )

    artifacts = {
        "Confusion Matrix Heatmap": cm_plot_path,
        "Per-Class F1 Bar Chart": f1_plot_path,
        "Grad-CAM XAI Diagnostic Grid": xai_grid_path,
        "Evaluation Metrics JSON": json_path
    }

    # 7. Save JSON and print console report
    save_metrics_json(
        metrics=metrics,
        eval_results=eval_results,
        model_path=model_path,
        dataset_path=valid_data_dir,
        device=device,
        batch_size=batch_size,
        artifacts=artifacts,
        output_path=json_path,
        classes=RICE_DISEASE_CLASSES
    )

    print_evaluation_summary(
        metrics=metrics,
        eval_results=eval_results,
        model_path=model_path,
        dataset_path=valid_data_dir,
        device=device,
        batch_size=batch_size,
        artifacts=artifacts,
        classes=RICE_DISEASE_CLASSES
    )

    return {
        "metrics": metrics,
        "eval_results": eval_results,
        "artifacts": artifacts
    }


# =============================================================================
# 8. Command-Line Entry Point & Standalone Fallback Demo
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Comprehensive Model Evaluation Suite for Rice Leaf Disease Classification (ResNet-50)."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./dataset/val",
        help="Path to evaluation image directory containing class subfolders (default: ./dataset/val)."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="best_rice_model.pth",
        help="Path to trained PyTorch model checkpoint (default: best_rice_model.pth)."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Directory to save evaluation plots and JSON summary (default: results)."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for DataLoader evaluation (default: 16)."
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Compute device: 'auto', 'cpu', or 'cuda' (default: auto)."
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=15,
        help="Number of synthetic samples to synthesize per class if dataset is absent (default: 15)."
    )

    args = parser.parse_args()

    # Execute end-to-end evaluation
    run_model_evaluation(
        data_dir=args.data_dir,
        model_path=args.model,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        device_name=args.device,
        samples_per_class=args.samples_per_class
    )
