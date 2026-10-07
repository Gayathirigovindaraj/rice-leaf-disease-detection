"""
Deep Learning Training Pipeline for Rice Leaf Disease Classification
======================================================================
Architecture: ResNet-50 Deep Convolutional Neural Network
Target Pathology Classes:
  0: Bacterial Leaf Blight (Xanthomonas oryzae pv. oryzae)
  1: Brown Spot (Bipolaris oryzae)
  2: Leaf Smut (Entyloma oryzae)
  3: Healthy Rice Leaf

Features:
  1. Transfer Learning & Fine-Tuning:
     - Pretrained ResNet-50 feature extractor backbone.
     - Custom classification head: Dropout(p=0.3) -> Linear(2048, 4).
  2. Data Augmentation & Preprocessing:
     - Geometric transformations: RandomHorizontalFlip, RandomVerticalFlip, RandomRotation(15).
     - Color jittering (brightness, contrast, saturation) simulating outdoor field lighting.
     - Standard ImageNet channel normalization.
  3. Optimization & Regularization:
     - AdamW optimizer with weight decay (1e-4).
     - Cross-Entropy Loss with label smoothing (0.1).
     - Cosine Annealing learning rate schedule.
  4. Validation & Checkpointing:
     - Evaluates validation accuracy after every epoch.
     - Tracks and saves best model checkpoint to 'best_rice_model.pth'.
  5. Standalone Execution & Synthetic Fallback:
     - Automatically generates diverse training samples if dataset folder is missing.
"""

import os
import sys
import time
import random
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import torchvision.transforms as transforms

from gradcam import (
    build_rice_classifier,
    RICE_DISEASE_CLASSES,
    get_image_transforms
)
from evaluate_model import (
    RiceLeafDataset,
    discover_dataset_samples,
    generate_synthetic_rice_leaf
)


def get_training_transforms(image_size: int = 224) -> transforms.Compose:
    """Data augmentation pipeline for training."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def prepare_training_dataset(
    data_dir: str = "./dataset",
    samples_per_class: int = 25
) -> List[Tuple[str, int]]:
    """
    Discover or generate training images for all 4 rice disease classes.
    """
    samples = discover_dataset_samples(data_dir)
    counts = {c: sum(1 for _, l in samples if l == i) for i, c in enumerate(RICE_DISEASE_CLASSES)}

    if len(samples) >= 20 and all(counts[c] >= 5 for c in RICE_DISEASE_CLASSES):
        print(f"[Dataset] Found existing dataset at '{data_dir}' with {len(samples)} images.")
        return samples

    # Auto-generate training dataset
    train_dir = Path(data_dir) / "train"
    print(f"[Dataset Fallback] Synthesizing {samples_per_class} training samples per class at '{train_dir}'...")

    generated: List[Tuple[str, int]] = []
    base_seed = 4200

    for c_idx, c_name in enumerate(RICE_DISEASE_CLASSES):
        cls_folder = train_dir / c_name
        cls_folder.mkdir(parents=True, exist_ok=True)

        for s_idx in range(samples_per_class):
            seed = base_seed + (c_idx * 200) + s_idx
            leaf_rgb = generate_synthetic_rice_leaf(c_name, seed=seed, size=(256, 256))
            pil_img = Image.fromarray(leaf_rgb)
            img_path = cls_folder / f"{c_name.lower().replace(' ', '_')}_trn_{s_idx + 1:03d}.jpg"
            pil_img.save(str(img_path))
            generated.append((str(img_path), c_idx))

    print(f"[Dataset Fallback] Generated {len(generated)} images across 4 classes.")
    return generated


def train_model(
    data_dir: str = "./dataset",
    output_checkpoint: str = "best_rice_model.pth",
    epochs: int = 15,
    batch_size: int = 16,
    lr: float = 1e-3,
    val_split: float = 0.2,
    device_name: str = "auto",
    freeze_backbone: bool = False
) -> nn.Module:
    """
    Execute end-to-end training and validation loop.
    """
    device = torch.device("cuda" if (device_name == "auto" and torch.cuda.is_available()) or device_name == "cuda" else "cpu")
    print(f"[Training] Using compute device: {device.type.upper()}")

    # 1. Dataset & Split
    all_samples = prepare_training_dataset(data_dir=data_dir, samples_per_class=25)
    random.seed(42)
    random.shuffle(all_samples)

    n_val = int(len(all_samples) * val_split)
    n_train = len(all_samples) - n_val
    train_samples = all_samples[:n_train]
    val_samples = all_samples[n_train:]

    train_dataset = RiceLeafDataset(samples=train_samples, transform=get_training_transforms(224))
    val_dataset = RiceLeafDataset(samples=val_samples, transform=get_image_transforms(224))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"[Training] Dataset Split: {len(train_dataset)} Train | {len(val_dataset)} Validation")

    # 2. Build Model
    model = build_rice_classifier(num_classes=len(RICE_DISEASE_CLASSES), pretrained_backbone=True)
    if freeze_backbone:
        for name, param in model.named_parameters():
            if not name.startswith("fc"):
                param.requires_grad = False
        print("[Training] Backbone weights frozen. Fine-tuning classification head.")
    else:
        print("[Training] Full network fine-tuning enabled.")

    model.to(device)

    # 3. Criterion & Optimizer
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_val_acc = 0.0
    start_time = time.time()

    print("\n" + "=" * 70)
    print(f"{'Epoch':<8} {'Train Loss':<14} {'Train Acc':<14} {'Val Loss':<14} {'Val Acc':<14}")
    print("=" * 70)

    for epoch in range(1, epochs + 1):
        # Training Phase
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0

        for tensors, labels, _ in train_loader:
            tensors, labels = tensors.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(tensors)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * tensors.size(0)
            preds = outputs.argmax(dim=1)
            train_correct += (preds == labels).sum().item()
            train_total += tensors.size(0)

        scheduler.step()

        # Validation Phase
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for tensors, labels, _ in val_loader:
                tensors, labels = tensors.to(device), labels.to(device)
                outputs = model(tensors)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * tensors.size(0)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += tensors.size(0)

        epoch_trn_loss = train_loss / max(1, train_total)
        epoch_trn_acc = train_correct / max(1, train_total)
        epoch_val_loss = val_loss / max(1, val_total)
        epoch_val_acc = val_correct / max(1, val_total)

        print(f"{epoch:<8d} {epoch_trn_loss:<14.4f} {epoch_trn_acc:<14.4f} {epoch_val_loss:<14.4f} {epoch_val_acc:<14.4f}")

        # Save Best Model
        if epoch_val_acc >= best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save(model.state_dict(), output_checkpoint)

    total_time = time.time() - start_time
    print("=" * 70)
    print(f"[Training Complete] Duration: {total_time:.2f}s | Peak Validation Accuracy: {best_val_acc * 100:.2f}%")
    print(f"[Checkpoint] Optimal weights persisted to '{output_checkpoint}'\n")

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ResNet-50 Rice Leaf Disease Classifier.")
    parser.add_argument("--data-dir", type=str, default="./dataset", help="Dataset directory path.")
    parser.add_argument("--output", type=str, default="best_rice_model.pth", help="Checkpoint save destination.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for DataLoader.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--device", type=str, default="auto", help="Compute device ('auto', 'cpu', 'cuda').")
    parser.add_argument("--freeze-backbone", action="store_true", help="Freeze ResNet-50 backbone layers.")

    args = parser.parse_args()
    train_model(
        data_dir=args.data_dir,
        output_checkpoint=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_name=args.device,
        freeze_backbone=args.freeze_backbone
    )
