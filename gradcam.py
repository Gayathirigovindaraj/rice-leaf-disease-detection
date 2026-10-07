"""
Grad-CAM (Gradient-weighted Class Activation Mapping) for PyTorch
===================================================================
Implementation for Convolutional Neural Network architectures (e.g., ResNet-50)
applied to rice leaf disease diagnosis.

Features:
  1. GradCAM class hooking into target convolutional layer (e.g., model.layer4[-1]).
  2. Backward gradient and forward activation caching.
  3. OpenCV heatmap generation, JET colormap mapping, and RGB alpha-blending.
  4. Standalone demonstration block loading model checkpoint ('best_rice_model.pth'),
     processing sample rice leaf image, and exporting overlay visualization.
"""

import os
import sys
import argparse
from typing import Optional, Tuple, List, Union

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
import torchvision.models as models
import torchvision.transforms as transforms


# Standard benchmark categories for rice leaf disease classification
RICE_DISEASE_CLASSES: List[str] = [
    "Bacterial Leaf Blight",
    "Brown Spot",
    "Leaf Smut",
    "Healthy Rice Leaf"
]


class GradCAM:
    """
    Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.
    Reference: Selvaraju et al., ICCV 2017 (https://arxiv.org/abs/1610.02391).
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        """
        Initialize GradCAM with a trained PyTorch model and target layer.

        Args:
            model: PyTorch classification model (nn.Module).
            target_layer: The target convolutional layer to inspect (e.g., model.layer4[-1]).
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None
        self.hook_handles: List[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        """Register forward and backward hooks on the target convolutional layer."""
        def forward_hook(module: nn.Module, input_tensor: Tuple[torch.Tensor], output_tensor: torch.Tensor):
            # Cache forward feature map activations [B, C, H, W]
            self.activations = output_tensor.detach()

        def backward_hook(module: nn.Module, grad_input: Tuple[torch.Tensor], grad_output: Tuple[torch.Tensor]):
            # Cache backward gradients w.r.t layer output activations [B, C, H, W]
            # grad_output[0] is d(Score)/d(A)
            self.gradients = grad_output[0].detach()

        # Forward hook
        h_fwd = self.target_layer.register_forward_hook(forward_hook)
        self.hook_handles.append(h_fwd)

        # Backward hook (using register_full_backward_hook for PyTorch >= 1.8)
        if hasattr(self.target_layer, "register_full_backward_hook"):
            h_bwd = self.target_layer.register_full_backward_hook(backward_hook)
        else:
            h_bwd = self.target_layer.register_backward_hook(backward_hook)
        self.hook_handles.append(h_bwd)

    def generate_cam(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None
    ) -> Tuple[np.ndarray, int, float]:
        """
        Generate 2D normalized Grad-CAM activation map for a given input tensor.

        Args:
            input_tensor: 4D Tensor [1, C, H, W] representing preprocessed input image.
            target_class: Integer class index to explain. If None, highest scoring class is used.

        Returns:
            cam: 2D numpy array of shape [H, W] normalized to [0.0, 1.0].
            pred_class: The predicted / targeted class index.
            pred_score: The model's softmax probability for the target class.
        """
        self.model.eval()
        self.gradients = None
        self.activations = None

        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)

        # Forward pass
        logits = self.model(input_tensor)
        probs = F.softmax(logits, dim=1)

        if target_class is None:
            target_class = int(torch.argmax(logits, dim=1).item())

        target_score = logits[0, target_class]
        prob_score = float(probs[0, target_class].item())

        # Zero gradients across all model parameters
        self.model.zero_grad()

        # Backward pass for target class logit score
        target_score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            raise RuntimeError(
                "Gradients or activations were not captured. "
                "Ensure target_layer is part of the computation graph."
            )

        # Gradients: [1, C, H_feat, W_feat]
        grads = self.gradients
        # Activations: [1, C, H_feat, W_feat]
        acts = self.activations

        # Global Average Pooling of gradients across spatial dimensions (H_feat, W_feat)
        # alpha_k^c = (1 / Z) * sum_i sum_j (d Y^c / d A_ij^k)
        weights = torch.mean(grads, dim=(2, 3), keepdim=True)  # [1, C, 1, 1]

        # Linear combination of forward feature maps weighted by alpha
        cam_tensor = torch.sum(weights * acts, dim=1, keepdim=True)  # [1, 1, H_feat, W_feat]

        # Apply ReLU: only positive influences heighten interest for target category
        cam_tensor = F.relu(cam_tensor)

        # Convert to 2D numpy array
        cam_arr = cam_tensor.squeeze().cpu().numpy()

        # Min-Max Normalization to [0.0, 1.0]
        cam_min, cam_max = np.min(cam_arr), np.max(cam_arr)
        if cam_max - cam_min > 1e-8:
            cam_norm = (cam_arr - cam_min) / (cam_max - cam_min)
        else:
            cam_norm = np.zeros_like(cam_arr)

        return cam_norm, target_class, prob_score

    def remove_hooks(self) -> None:
        """Remove hooks to prevent memory leaks."""
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles.clear()

    def __del__(self):
        self.remove_hooks()


# =====================================================================
# Image Preprocessing and Heatmap Overlay Utilities
# =====================================================================

def get_image_transforms(image_size: int = 224) -> transforms.Compose:
    """Standard ImageNet preprocessing pipeline."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def preprocess_image(
    image_input: Union[str, np.ndarray, Image.Image],
    image_size: int = 224,
    device: torch.device = torch.device("cpu")
) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Load and preprocess image for CNN inference.

    Returns:
        input_tensor: 4D PyTorch tensor [1, 3, image_size, image_size]
        original_rgb: Original image as uint8 numpy array [H, W, 3] in RGB
    """
    if isinstance(image_input, str):
        if not os.path.exists(image_input):
            raise FileNotFoundError(f"Image file not found: {image_input}")
        pil_img = Image.open(image_input).convert("RGB")
    elif isinstance(image_input, np.ndarray):
        if image_input.shape[2] == 3:
            pil_img = Image.fromarray(image_input)
        else:
            raise ValueError("Input numpy array must have 3 channels.")
    elif isinstance(image_input, Image.Image):
        pil_img = image_input.convert("RGB")
    else:
        raise TypeError(f"Unsupported image type: {type(image_input)}")

    original_rgb = np.array(pil_img)

    transform = get_image_transforms(image_size=image_size)
    tensor = transform(pil_img).unsqueeze(0).to(device)

    return tensor, original_rgb


def overlay_cam_on_image(
    img_rgb: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.5,
    colormap: int = cv2.COLORMAP_JET
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Resize CAM activation map, apply OpenCV colormap, and alpha-blend with RGB image.

    Args:
        img_rgb: Original RGB image array (uint8, shape [H, W, 3]).
        cam: 2D numpy array with values in [0.0, 1.0].
        alpha: Weight for heatmap in the overlay blend (0.0 to 1.0).
        colormap: OpenCV color map (e.g. cv2.COLORMAP_JET, cv2.COLORMAP_VIRIDIS).

    Returns:
        overlay_rgb: Alpha-blended image array (uint8, shape [H, W, 3]).
        heatmap_rgb: Pure color-mapped heatmap array in RGB (uint8, shape [H, W, 3]).
    """
    h, w = img_rgb.shape[:2]

    # Resize CAM to match original image spatial dimensions
    cam_resized = cv2.resize(cam, (w, h), interpolation=cv2.INTER_LINEAR)

    # Convert to 8-bit unsigned integer [0, 255]
    heatmap_uint8 = np.uint8(255.0 * np.clip(cam_resized, 0.0, 1.0))

    # Apply color map (produces BGR image in OpenCV)
    heatmap_bgr = cv2.applyColorMap(heatmap_uint8, colormap)

    # Convert BGR to RGB
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    # Ensure img_rgb is uint8
    if img_rgb.dtype != np.uint8:
        if np.max(img_rgb) <= 1.0:
            img_rgb = np.uint8(255.0 * img_rgb)
        else:
            img_rgb = np.uint8(img_rgb)

    # Blend original image and heatmap: overlay = (1 - alpha) * img + alpha * heatmap
    overlay_rgb = cv2.addWeighted(img_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)

    return overlay_rgb, heatmap_rgb


# =====================================================================
# Model Architecture & Checkpoint Loader
# =====================================================================

def build_rice_classifier(num_classes: int = 4, pretrained_backbone: bool = True) -> nn.Module:
    """
    Build ResNet-50 image classification model customized for rice leaf diseases.
    """
    try:
        weights = models.ResNet50_Weights.DEFAULT if pretrained_backbone else None
        model = models.resnet50(weights=weights)
    except Exception:
        # Fallback for older torchvision versions
        model = models.resnet50(pretrained=pretrained_backbone)

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes)
    )
    return model


def load_model_checkpoint(
    checkpoint_path: str = "best_rice_model.pth",
    num_classes: int = 4,
    device: torch.device = torch.device("cpu")
) -> nn.Module:
    """
    Load trained ResNet-50 checkpoint. If checkpoint does not exist,
    returns an initialized model with standard pretrained ImageNet weights for demo.
    """
    model = build_rice_classifier(num_classes=num_classes, pretrained_backbone=True)
    model.to(device)

    if os.path.exists(checkpoint_path):
        print(f"[Grad-CAM] Loading checkpoint from '{checkpoint_path}'...")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        elif isinstance(checkpoint, dict):
            model.load_state_dict(checkpoint)
        else:
            model = checkpoint
        print("[Grad-CAM] Checkpoint loaded successfully.")
    else:
        print(f"[Grad-CAM] Notice: Checkpoint '{checkpoint_path}' not found on disk.")
        print("[Grad-CAM] Initializing ResNet-50 with pretrained feature extractor for demonstration.")
        # Save a sample weights checkpoint for reproducible testing
        torch.save(model.state_dict(), checkpoint_path)
        print(f"[Grad-CAM] Created demo checkpoint: '{checkpoint_path}'")

    model.eval()
    return model


def create_synthetic_rice_leaf_image(output_path: str = "sample_rice_leaf.jpg") -> str:
    """
    Generate a synthetic rice leaf image with visible lesion spots
    to allow immediate standalone testing if no dataset image is provided.
    """
    h, w = 300, 300
    # Background: pale neutral green field
    img = np.full((h, w, 3), (220, 235, 215), dtype=np.uint8)

    # Leaf blade contour: elongated rice leaf blade running diagonally
    pts = np.array([[30, 280], [130, 160], [270, 20], [260, 40], [160, 190], [50, 290]], dtype=np.int32)
    cv2.fillPoly(img, [pts], (45, 140, 50))  # Green blade

    # Leaf center midrib vein
    cv2.line(img, (40, 285), (265, 30), (70, 175, 75), 2)

    # Brown spot lesion 1 (target focus)
    cv2.ellipse(img, (150, 170), (16, 7), 45, 0, 360, (40, 70, 140), -1)   # Dark brown necrotic center
    cv2.ellipse(img, (150, 170), (22, 10), 45, 0, 360, (20, 170, 220), 2)  # Yellow chlorotic halo

    # Brown spot lesion 2
    cv2.ellipse(img, (190, 120), (12, 5), 40, 0, 360, (35, 65, 130), -1)
    cv2.ellipse(img, (190, 120), (17, 8), 40, 0, 360, (25, 160, 215), 2)

    # Save as BGR for OpenCV
    img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, img_bgr)
    print(f"[Grad-CAM] Generated synthetic rice leaf demo image: '{output_path}'")
    return output_path


# =====================================================================
# Standalone Execution & Verification Demo
# =====================================================================

def main():
    parser = argparse.ArgumentParser(description="Grad-CAM for Rice Leaf Disease CNN Classifier")
    parser.add_argument("--image", type=str, default="sample_rice_leaf.jpg", help="Path to input rice leaf image")
    parser.add_argument("--checkpoint", type=str, default="best_rice_model.pth", help="Path to model weights checkpoint (.pth)")
    parser.add_argument("--output", type=str, default="gradcam_rice_leaf_overlay.jpg", help="Path to save overlay result")
    parser.add_argument("--target-class", type=int, default=None, help="Class index to explain (None = top predicted)")
    parser.add_argument("--alpha", type=float, default=0.55, help="Heatmap opacity alpha (0.0 to 1.0)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n=======================================================")
    print(f" GRAD-CAM FOR RICE LEAF DISEASE CLASSIFICATION (PyTorch)")
    print(f" Device: {device} | Backend: OpenCV {cv2.__version__}")
    print(f"=======================================================")

    # 1. Ensure sample image exists (create demo image if missing)
    if not os.path.exists(args.image):
        print(f"[Grad-CAM] Image '{args.image}' not found. Creating synthetic demonstration image...")
        args.image = create_synthetic_rice_leaf_image(args.image)

    # 2. Load model architecture & weights
    model = load_model_checkpoint(
        checkpoint_path=args.checkpoint,
        num_classes=len(RICE_DISEASE_CLASSES),
        device=device
    )

    # 3. Hook target layer: last residual block of ResNet-50 layer4
    target_layer = model.layer4[-1]
    print(f"[Grad-CAM] Target layer hooked: {target_layer.__class__.__name__} (model.layer4[-1])")

    grad_cam = GradCAM(model=model, target_layer=target_layer)

    # 4. Preprocess input image
    input_tensor, original_rgb = preprocess_image(args.image, image_size=224, device=device)

    # 5. Generate Grad-CAM activation map
    cam, pred_class_idx, pred_confidence = grad_cam.generate_cam(
        input_tensor=input_tensor,
        target_class=args.target_class
    )

    class_name = (
        RICE_DISEASE_CLASSES[pred_class_idx]
        if pred_class_idx < len(RICE_DISEASE_CLASSES)
        else f"Class_{pred_class_idx}"
    )

    print(f"\n[Inference Result]")
    print(f"  Target Explaining Class : {class_name} (Index: {pred_class_idx})")
    print(f"  Model Softmax Confidence : {pred_confidence * 100.0:.2f}%")
    print(f"  CAM Activation Range    : [{cam.min():.3f}, {cam.max():.3f}]")

    # 6. Apply OpenCV Jet Colormap & Blend with Original RGB Image
    overlay_rgb, heatmap_rgb = overlay_cam_on_image(
        img_rgb=original_rgb,
        cam=cam,
        alpha=args.alpha,
        colormap=cv2.COLORMAP_JET
    )

    # 7. Add annotation header banner
    h, w = overlay_rgb.shape[:2]
    annotated = overlay_rgb.copy()
    banner_text = f"Grad-CAM: {class_name} ({pred_confidence*100:.1f}%)"
    cv2.rectangle(annotated, (0, 0), (w, 36), (20, 20, 20), -1)
    cv2.putText(
        annotated,
        banner_text,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    # Save to disk (Convert RGB to BGR for cv2.imwrite)
    annotated_bgr = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
    cv2.imwrite(args.output, annotated_bgr)

    # Clean up hooks
    grad_cam.remove_hooks()

    print(f"\n[Visualization Output]")
    print(f"  Heatmap Overlay Saved To: {os.path.abspath(args.output)}")
    print(f"  Resolution              : {w} x {h}")
    print(f"=======================================================\n")


if __name__ == "__main__":
    main()
