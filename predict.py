"""
End-to-End Inference & Early Warning Advisory Pipeline for Rice Leaf Diseases
================================================================================
Integrates:
  1. Deep CNN Classifier Inference (ResNet-50) on Rice Foliar Pathologies.
  2. Visual Explainability via Grad-CAM (Target layer: model.layer4[-1]).
  3. Image & CAM-Guided Lesion Severity Quantification (IRRI SES / ICAR scale).
  4. Agronomic Crop Loss Estimation & ICAR Agrochemical Early Warning Advisory.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

# Import core submodules
from gradcam import (
    GradCAM,
    RICE_DISEASE_CLASSES,
    preprocess_image,
    overlay_cam_on_image,
    load_model_checkpoint,
    create_synthetic_rice_leaf_image
)
from yield_predictor import (
    calculate_severity_score,
    predict_yield_loss,
    IRRI_SEVERITY_SCALE,
    STAGE_SENSITIVITY
)


def format_advisory_banner(risk_tier: str) -> str:
    """Return colored/formatted risk status for console reporting."""
    if "Critical" in risk_tier:
        return "[CRITICAL EMERGENCY - IMMEDIATE ACTION REQUIRED]"
    elif "High" in risk_tier:
        return "[HIGH RISK - AGROCHEMICAL INTERVENTION RECOMMENDED]"
    elif "Moderate" in risk_tier:
        return "[MODERATE RISK - MONITOR & PREVENTATIVE SPRAY]"
    else:
        return "[LOW RISK - ROUTINE SURVEILLANCE]"


def print_advisory_report(report: Dict[str, Any]) -> None:
    """
    Format and print a clean, terminal-friendly Early Warning Advisory Report.
    """
    pred = report["prediction"]
    sev = report["severity"]
    yld = report["yield_loss"]
    adv = yld["icar_management_advisory"]
    risk = yld["risk_classification"]

    line_sep = "=" * 80
    sub_sep = "-" * 80

    print(f"\n{line_sep}")
    print("      ICAR-IRRI RICE DISEASE EARLY WARNING & CROP DAMAGE ADVISORY REPORT")
    print(f"                Status: {format_advisory_banner(risk)}")
    print(f"{line_sep}")

    print("\n[1. DIAGNOSTIC INFERENCE & VISUAL EXPLAINABILITY]")
    print(f"  * Detected Pathogen        : {pred['predicted_class']}")
    print(f"  * Model Classification Conf : {pred['confidence_pct']:.2f}%")
    print(f"  * Top-3 Probabilities       :")
    for cls_name, prob in pred["all_class_probabilities"].items():
        bar = "#" * int(prob * 25)
        print(f"      - {cls_name:<24}: {prob*100:5.2f}% | {bar}")
    print(f"  * Explainability Technique : Grad-CAM (Gradient-Weighted Class Activation Mapping)")
    print(f"  * Target Conv Layer Hooked : {pred['target_layer']}")
    print(f"  * Heatmap Visualization    : {report['output_overlay_path']}")

    print(f"\n{sub_sep}")
    print("[2. CANOPY DAMAGE & SEVERITY ASSESSMENT (IRRI / ICAR STANDARD)]")
    print(f"  * Affected Leaf Canopy Area: {sev['affected_percentage']:.2f}%")
    print(f"  * IRRI Severity Scale Grade: Grade {sev['severity_grade']} ({sev['severity_category']})")
    print(f"  * Diagnostic Description   : {sev['grade_description']}")
    print(f"  * Lesion Quantification    : {sev['lesion_pixels']:,} diseased px / {sev['total_leaf_pixels']:,} canopy px")
    print(f"  * Quantification Method    : {sev['estimation_mode']}")

    print(f"\n{sub_sep}")
    print("[3. AGRONOMIC YIELD LOSS FORECAST & VULNERABILITY]")
    print(f"  * Phenological Growth Stage: {yld['growth_stage']}")
    print(f"  * Stage Vulnerability Coef : {yld['stage_sensitivity_factor']:.2f}x (Meiosis & sink disruption sensitivity)")
    print(f"  * Environmental Multiplier : {yld['weather_risk_multiplier']:.2f}x")
    if yld["weather_diagnostic_notes"]:
        for note in yld["weather_diagnostic_notes"]:
            print(f"      - Microclimate Trigger : {note}")
    print(f"\n  >>> FORECASTED YIELD LOSS  : {yld['expected_yield_loss_pct']:.1f}%")
    print(f"  >>> ESTIMATED DAMAGE RANGE : [{yld['yield_loss_range_pct'][0]:.1f}% - {yld['yield_loss_range_pct'][1]:.1f}%]")
    print(f"  >>> ACTION ALERT LEVEL     : {risk}")

    print(f"\n{sub_sep}")
    print("[4. TARGETED ICAR EXTENSION MANAGEMENT ADVISORY]")
    print("  * RECOMMENDED AGROCHEMICAL INTERVENTION:")
    print(f"      {adv['chemical']}")
    print("  * CULTURAL & NUTRIENT CONTROL PRACTICES:")
    print(f"      {adv['cultural']}")
    print(f"\n{line_sep}\n")


def analyze_rice_leaf(
    image_path: str,
    model_path: str = "best_rice_model.pth",
    growth_stage: str = "Panicle Initiation",
    temp_c: float = 28.0,
    humidity_pct: float = 85.0,
    rainfall_mm: float = 12.0,
    output_dir: str = "results",
    target_class: Optional[int] = None,
    target_disease: Optional[str] = None
) -> Dict[str, Any]:
    """
    Execute full end-to-end pipeline:
      1. Preprocess leaf image.
      2. Run CNN inference & compute softmax class distribution.
      3. Generate Grad-CAM activation map & overlay on RGB image.
      4. Quantify lesion percentage and IRRI SES severity grade.
      5. Predict potential yield reduction range and ICAR advisories.
      6. Export overlay graphic & report JSON.
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Input leaf image not found at '{image_path}'")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Load model checkpoint
    model = load_model_checkpoint(
        checkpoint_path=model_path,
        num_classes=len(RICE_DISEASE_CLASSES),
        device=device
    )

    # 2. Hook target layer: last bottleneck block of layer4
    target_layer = model.layer4[-1]
    grad_cam = GradCAM(model=model, target_layer=target_layer)

    # 3. Preprocess image
    input_tensor, original_rgb = preprocess_image(
        image_input=image_path,
        image_size=224,
        device=device
    )

    # 4. Model forward pass & Grad-CAM generation
    cam_heatmap, pred_class_idx, pred_confidence = grad_cam.generate_cam(
        input_tensor=input_tensor,
        target_class=target_class
    )

    # Compute full softmax probability distribution
    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()

    class_probs = {
        RICE_DISEASE_CLASSES[i]: float(probs[i])
        for i in range(len(RICE_DISEASE_CLASSES))
    }

    predicted_disease_name = target_disease or RICE_DISEASE_CLASSES[pred_class_idx]

    # 5. Overlay Grad-CAM heatmap on input RGB image
    overlay_rgb, heatmap_rgb = overlay_cam_on_image(
        img_rgb=original_rgb,
        cam=cam_heatmap,
        alpha=0.52,
        colormap=cv2.COLORMAP_JET
    )

    # Render header info on overlay image
    h, w = overlay_rgb.shape[:2]
    annotated = overlay_rgb.copy()
    header_text = f"{predicted_disease_name} ({pred_confidence * 100:.1f}%)"
    cv2.rectangle(annotated, (0, 0), (w, 36), (15, 15, 15), -1)
    cv2.putText(
        annotated,
        header_text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    # Save overlay image
    image_stem = Path(image_path).stem
    overlay_filename = f"gradcam_overlay_{image_stem}.jpg"
    overlay_path = out_dir / overlay_filename
    cv2.imwrite(str(overlay_path), cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR))

    # 6. Calculate lesion severity score
    severity_results = calculate_severity_score(
        image_rgb=original_rgb,
        cam_heatmap=cam_heatmap,
        cam_threshold=0.40
    )

    # 7. Predict agronomic yield loss & management recommendations
    yield_loss_results = predict_yield_loss(
        disease_name=predicted_disease_name,
        severity_input=severity_results["affected_percentage"],
        crop_stage=growth_stage,
        temperature_c=temp_c,
        relative_humidity_pct=humidity_pct,
        rainfall_mm=rainfall_mm
    )

    # 8. Clean up hooks
    grad_cam.remove_hooks()

    # Package full report dictionary
    pipeline_report = {
        "input_image": str(os.path.abspath(image_path)),
        "output_overlay_path": str(os.path.abspath(overlay_path)),
        "prediction": {
            "predicted_class": predicted_disease_name,
            "predicted_class_index": int(pred_class_idx),
            "confidence_pct": round(float(pred_confidence * 100.0), 2),
            "all_class_probabilities": class_probs,
            "target_layer": f"ResNet50.{target_layer.__class__.__name__} (layer4[-1])"
        },
        "severity": severity_results,
        "yield_loss": yield_loss_results,
        "environmental_conditions": {
            "temperature_c": temp_c,
            "relative_humidity_pct": humidity_pct,
            "rainfall_mm": rainfall_mm,
            "growth_stage": growth_stage
        }
    }

    # Save report JSON
    json_path = out_dir / f"early_warning_report_{image_stem}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(pipeline_report, f, indent=2)

    pipeline_report["report_json_path"] = str(os.path.abspath(json_path))

    # Print terminal report
    print_advisory_report(pipeline_report)

    return pipeline_report


# =====================================================================
# CLI Entry Point & Standalone Verification Demo
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="End-to-End Rice Disease Inference, Explainability, & Yield Loss Predictor",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--image",
        type=str,
        default="sample_rice_leaf.jpg",
        help="Path to input rice leaf image (creates synthetic sample if missing)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="best_rice_model.pth",
        help="Path to trained PyTorch ResNet-50 weights checkpoint (.pth)"
    )
    parser.add_argument(
        "--growth-stage",
        type=str,
        default="Panicle Initiation",
        help="Rice growth stage (e.g. Tillering, Panicle Initiation, Flowering, Grain Filling)"
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=28.0,
        help="Field ambient temperature in degrees Celsius"
    )
    parser.add_argument(
        "--humidity",
        type=float,
        default=85.0,
        help="Ambient relative humidity percentage (0-100)"
    )
    parser.add_argument(
        "--rainfall",
        type=float,
        default=12.0,
        help="Recent 24-48h cumulative rainfall in mm"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results",
        help="Destination directory for visual overlays and JSON reports"
    )
    parser.add_argument(
        "--disease",
        type=str,
        default=None,
        help="Explicit disease override for agronomic loss simulation (e.g. Blast, Bacterial Leaf Blight, Brown Spot, Sheath Blight)"
    )
    parser.add_argument(
        "--target-class",
        type=int,
        default=None,
        help="Specific class index (0-3) to explain with Grad-CAM (None = top predicted class)"
    )

    args = parser.parse_args()

    # Fallback verification demo: create sample image if specified path does not exist
    if not os.path.exists(args.image):
        print(f"[Pipeline] Notice: Image '{args.image}' not found.")
        print(f"[Pipeline] Generating synthetic symptomatic rice leaf blade for demonstration...")
        create_synthetic_rice_leaf_image(args.image)

    # Run complete analysis
    analyze_rice_leaf(
        image_path=args.image,
        model_path=args.model,
        growth_stage=args.growth_stage,
        temp_c=args.temp,
        humidity_pct=args.humidity,
        rainfall_mm=args.rainfall,
        output_dir=args.output_dir,
        target_class=args.target_class,
        target_disease=args.disease
    )


if __name__ == "__main__":
    main()
