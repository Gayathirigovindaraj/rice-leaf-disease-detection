"""
Comprehensive Automated Test Suite for Rice Disease & Yield Loss Prediction Pipeline
====================================================================================
Validates:
  1. Model Checkpoint Loading & Forward Tensor Inference (ResNet-50)
  2. Grad-CAM Spatial Activation Extraction, Heatmap Normalization & Hook Cleanup
  3. Lesion Severity Quantification & IRRI SES (0-9) Grading Logic
  4. Agronomic Yield Loss Forecasting, Boundary Clamping & Stage Multipliers
  5. End-to-End Diagnostic Pipeline (Leaf Image -> Grad-CAM -> Advisory Report)

Execution:
  python test_pipeline.py
  or
  pytest test_pipeline.py -v
"""

import os
import sys
import unittest
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# Import system modules under test
from gradcam import (
    GradCAM,
    load_model_checkpoint,
    build_rice_classifier,
    preprocess_image,
    overlay_cam_on_image,
    create_synthetic_rice_leaf_image,
    RICE_DISEASE_CLASSES
)
from yield_predictor import (
    calculate_severity_score,
    predict_yield_loss,
    map_percentage_to_grade,
    STAGE_SENSITIVITY,
    PATHOGEN_PROFILES
)
from predict import analyze_rice_leaf


class TestRiceDiseasePipeline(unittest.TestCase):
    """Automated integration and unit test suite for the rice pathology pipeline."""

    @classmethod
    def setUpClass(cls):
        """Prepare testing environment, device, and sample assets."""
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cls.checkpoint_path = "best_rice_model.pth"
        cls.sample_image_path = "sample_rice_leaf.jpg"

        # Ensure benchmark sample image exists
        if not os.path.exists(cls.sample_image_path):
            create_synthetic_rice_leaf_image(cls.sample_image_path)

        # Load model instance
        cls.model = load_model_checkpoint(
            checkpoint_path=cls.checkpoint_path,
            num_classes=len(RICE_DISEASE_CLASSES),
            device=cls.device
        )
        cls.model.eval()

    # =========================================================================
    # Test 1: Model Loading & Forward Inference
    # =========================================================================
    def test_model_inference(self):
        """
        Verify that best_rice_model.pth loads, processes a standard (1, 3, 224, 224)
        input tensor, and outputs valid logits and softmax probabilities across 4 classes.
        """
        self.assertIsNotNone(self.model, "Failed to instantiate ResNet-50 model.")
        self.assertEqual(len(RICE_DISEASE_CLASSES), 4, "RICE_DISEASE_CLASSES must contain exactly 4 categories.")

        # Standard batch size 1 tensor
        input_tensor = torch.randn(1, 3, 224, 224, device=self.device)

        with torch.no_grad():
            logits = self.model(input_tensor)

        # Check logits shape and type
        self.assertEqual(logits.shape, (1, 4), f"Expected logits shape (1, 4), got {logits.shape}")
        self.assertFalse(torch.isnan(logits).any(), "Model output logits contain NaN values.")
        self.assertFalse(torch.isinf(logits).any(), "Model output logits contain Inf values.")

        # Softmax normalization check
        probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()
        self.assertEqual(len(probs), 4, "Probability distribution must span 4 classes.")
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=5, msg="Softmax probabilities must sum to 1.0.")
        self.assertTrue((probs >= 0.0).all() and (probs <= 1.0).all(), "Probabilities must be bounded in [0.0, 1.0].")

        pred_idx = int(np.argmax(probs))
        self.assertIn(pred_idx, [0, 1, 2, 3], "Predicted class index must be within {0, 1, 2, 3}.")

    # =========================================================================
    # Test 2: Grad-CAM Explainability & Hook Lifecycle
    # =========================================================================
    def test_gradcam_generation(self):
        """
        Verify GradCAM hooks into model.layer4[-1], computes feature activations and gradients,
        generates normalized [0, 1] heatmaps, and cleanly removes hooks without memory leaks.
        """
        target_layer = self.model.layer4[-1]
        grad_cam = GradCAM(model=self.model, target_layer=target_layer)

        # Verify hooks registered
        self.assertEqual(len(grad_cam.hook_handles), 2, "Expected 2 active hooks (forward and backward).")

        input_tensor = torch.randn(1, 3, 224, 224, device=self.device)
        cam_map, pred_class, pred_score = grad_cam.generate_cam(input_tensor, target_class=1)

        # Validate CAM properties
        self.assertIsInstance(cam_map, np.ndarray, "CAM activation map must be a numpy ndarray.")
        self.assertEqual(cam_map.ndim, 2, "CAM map must be a 2D spatial array.")
        self.assertEqual(pred_class, 1, "Target class index must match requested target_class.")
        self.assertGreaterEqual(pred_score, 0.0, "Prediction score must be non-negative.")
        self.assertLessEqual(pred_score, 1.0, "Prediction score must be <= 1.0.")

        # Value bounds [0.0, 1.0]
        self.assertGreaterEqual(float(np.min(cam_map)), 0.0, "CAM minimum must be >= 0.0.")
        self.assertLessEqual(float(np.max(cam_map)), 1.0, "CAM maximum must be <= 1.0.")

        # Test overlay blending with dummy RGB image
        dummy_rgb = np.full((224, 224, 3), 128, dtype=np.uint8)
        overlay_rgb, heatmap_rgb = overlay_cam_on_image(dummy_rgb, cam_map, alpha=0.5)

        self.assertEqual(overlay_rgb.shape, (224, 224, 3), "Overlay image shape must match input dimensions.")
        self.assertEqual(overlay_rgb.dtype, np.uint8, "Overlay must be uint8 type.")
        self.assertEqual(heatmap_rgb.shape, (224, 224, 3), "Heatmap image shape must match input dimensions.")

        # Test hook removal
        grad_cam.remove_hooks()
        self.assertEqual(len(grad_cam.hook_handles), 0, "Hook handles must be empty after remove_hooks().")

    # =========================================================================
    # Test 3: Severity Calculation & IRRI SES Grading
    # =========================================================================
    def test_severity_calculation(self):
        """
        Verify calculate_severity_score and map_percentage_to_grade correctly map
        lesion percentages to standard IRRI SES discrete grades (0, 1, 3, 5, 7, 9).
        """
        # Test boundary percentage mappings according to IRRI_SEVERITY_SCALE
        test_cases = [
            (0.0, 0, "Immune / Healthy"),
            (5.0, 1, "Mild"),
            (18.0, 3, "Moderate"),
            (35.0, 5, "High"),
            (60.0, 7, "Severe"),
            (85.0, 9, "Very Severe")
        ]

        for pct, expected_grade, expected_category in test_cases:
            grade, category, desc = map_percentage_to_grade(pct)
            self.assertEqual(
                grade, expected_grade,
                f"Percentage {pct}% expected IRRI SES grade {expected_grade}, got {grade}."
            )
            self.assertEqual(
                category, expected_category,
                f"Percentage {pct}% expected category '{expected_category}', got '{category}'."
            )

        # Test calculate_severity_score with a synthetic leaf
        h, w = 200, 200
        # Fully green leaf image
        clean_leaf = np.full((h, w, 3), (45, 150, 50), dtype=np.uint8)
        sev_clean = calculate_severity_score(clean_leaf, cam_heatmap=None)

        self.assertIn("affected_percentage", sev_clean)
        self.assertIn("severity_grade", sev_clean)
        self.assertIn("severity_category", sev_clean)
        self.assertIn("estimation_mode", sev_clean)
        self.assertGreaterEqual(sev_clean["affected_percentage"], 0.0)
        self.assertLessEqual(sev_clean["affected_percentage"], 100.0)

    # =========================================================================
    # Test 4: Agronomic Yield Loss Engine & Edge Constraints
    # =========================================================================
    def test_yield_loss_bounds(self):
        """
        Verify predict_yield_loss handles boundary inputs (0% vs 100%), stage sensitivities,
        and microclimate triggers while keeping losses strictly bounded in [0.0, 100.0].
        """
        diseases = ["Bacterial Leaf Blight", "Brown Spot", "Rice Blast", "Sheath Blight", "Healthy"]

        for d_name in diseases:
            # Case A: 0% severity at vegetative Tillering stage
            loss_0 = predict_yield_loss(
                disease_name=d_name,
                severity_input=0.0,
                crop_stage="Tillering"
            )
            min_0, max_0 = loss_0["yield_loss_range_pct"]
            self.assertGreaterEqual(min_0, 0.0)
            self.assertLessEqual(max_0, 100.0)
            self.assertLessEqual(min_0, max_0)
            self.assertGreaterEqual(loss_0["expected_yield_loss_pct"], 0.0)

            # Case B: 100% severity at critical Flowering stage under severe microclimate
            loss_100 = predict_yield_loss(
                disease_name=d_name,
                severity_input=100.0,
                crop_stage="Flowering",
                temperature_c=28.0,
                relative_humidity_pct=95.0,
                rainfall_mm=25.0
            )
            min_100, max_100 = loss_100["yield_loss_range_pct"]
            self.assertGreaterEqual(min_100, 0.0)
            self.assertLessEqual(max_100, 100.0)
            self.assertLessEqual(min_100, max_100)
            self.assertLessEqual(loss_100["expected_yield_loss_pct"], 100.0)

        # Stage sensitivity ordering verification: Flowering > Panicle Initiation > Tillering > Dough
        sev_test = 20.0
        loss_tillering = predict_yield_loss("Brown Spot", sev_test, "Tillering")["expected_yield_loss_pct"]
        loss_panicle = predict_yield_loss("Brown Spot", sev_test, "Panicle Initiation")["expected_yield_loss_pct"]
        loss_flowering = predict_yield_loss("Brown Spot", sev_test, "Flowering")["expected_yield_loss_pct"]
        loss_dough = predict_yield_loss("Brown Spot", sev_test, "dough / maturity")["expected_yield_loss_pct"]

        self.assertGreater(loss_panicle, loss_tillering, "Panicle Initiation loss must exceed Tillering loss.")
        self.assertGreater(loss_flowering, loss_panicle, "Flowering loss must exceed Panicle Initiation loss.")
        self.assertGreater(loss_tillering, loss_dough, "Tillering loss must exceed Dough / Maturity loss.")

        # Weather trigger verification: Favorable microclimate must escalate loss multiplier
        loss_benign = predict_yield_loss("Brown Spot", sev_test, "Flowering", temperature_c=15.0, relative_humidity_pct=50.0)
        loss_hostile = predict_yield_loss("Brown Spot", sev_test, "Flowering", temperature_c=28.0, relative_humidity_pct=92.0)
        self.assertGreater(
            loss_hostile["weather_risk_multiplier"], loss_benign["weather_risk_multiplier"],
            "Hostile microclimate must produce higher risk multiplier than cold/dry conditions."
        )

    # =========================================================================
    # Test 5: End-to-End Diagnostic Pipeline
    # =========================================================================
    def test_end_to_end_analyze(self):
        """
        Verify analyze_rice_leaf runs end-to-end on a test image, producing
        valid prediction dictionaries, overlay visualization files, and structured JSON reports.
        """
        output_dir = "results/test_artifacts"
        os.makedirs(output_dir, exist_ok=True)

        report = analyze_rice_leaf(
            image_path=self.sample_image_path,
            model_path=self.checkpoint_path,
            growth_stage="Panicle Initiation",
            temp_c=28.5,
            humidity_pct=87.0,
            rainfall_mm=14.0,
            output_dir=output_dir
        )

        # 1. Check top-level dictionary structure
        required_keys = ["input_image", "output_overlay_path", "prediction", "severity", "yield_loss", "environmental_conditions", "report_json_path"]
        for key in required_keys:
            self.assertIn(key, report, f"End-to-end report missing top-level key: '{key}'")

        # 2. Check prediction sub-dictionary
        pred = report["prediction"]
        self.assertIn(pred["predicted_class"], RICE_DISEASE_CLASSES)
        self.assertGreaterEqual(pred["confidence_pct"], 0.0)
        self.assertLessEqual(pred["confidence_pct"], 100.0)
        self.assertEqual(len(pred["all_class_probabilities"]), 4)

        # 3. Check severity sub-dictionary
        sev = report["severity"]
        self.assertIn("affected_percentage", sev)
        self.assertIn("severity_grade", sev)
        self.assertIn(sev["severity_grade"], [0, 1, 3, 5, 7, 9])

        # 4. Check yield loss sub-dictionary
        yld = report["yield_loss"]
        self.assertIn("expected_yield_loss_pct", yld)
        self.assertIn("yield_loss_range_pct", yld)
        self.assertIn("risk_classification", yld)
        self.assertIn("icar_management_advisory", yld)

        # 5. Check physical file persistence
        overlay_file = report["output_overlay_path"]
        json_file = report["report_json_path"]

        self.assertTrue(os.path.exists(overlay_file), f"Generated overlay file '{overlay_file}' does not exist on disk.")
        self.assertGreater(os.path.getsize(overlay_file), 0, "Overlay file is empty (0 bytes).")

        self.assertTrue(os.path.exists(json_file), f"Generated JSON report file '{json_file}' does not exist on disk.")
        self.assertGreater(os.path.getsize(json_file), 0, "Report JSON file is empty (0 bytes).")


# =============================================================================
# Standalone CLI Test Runner
# =============================================================================

def run_tests_with_summary() -> bool:
    """Run test suite and display structured console summary."""
    sep = "=" * 80
    print(f"\n{sep}")
    print(" RICE DISEASE & YIELD LOSS PREDICTION PIPELINE - AUTOMATED TEST SUITE")
    print(f"{sep}\n")

    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestRiceDiseasePipeline)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print(f"\n{sep}")
    print(f" TEST RUN RESULTS SUMMARY:")
    print(f"  * Total Tests Executed: {result.testsRun}")
    print(f"  * Successful Passes   : {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"  * Failures Encountered: {len(result.failures)}")
    print(f"  * Errors Encountered  : {len(result.errors)}")
    status = "SUCCESS [ALL TESTS PASSED]" if result.wasSuccessful() else "FAILURE [TESTS FAILED]"
    print(f"  * Overall Test Status : {status}")
    print(f"{sep}\n")

    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests_with_summary()
    sys.exit(0 if success else 1)
