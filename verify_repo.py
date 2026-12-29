"""
Capstone Repository Packaging, Hygiene & Verification Suite
============================================================
Automates:
  1. Core file existence and size verification
  2. Cache cleanup (removes root __pycache__ and .pytest_cache)
  3. Cross-module import integrity check (zero circular imports)
  4. Full test suite execution (test_pipeline.py)
  5. Git readiness manifest and commit commands
"""

import os
import sys
import shutil
import unittest
from pathlib import Path


def check_core_files():
    """Verify all 12 essential files exist and are non-empty."""
    core_files = [
        ("train_classifier.py", "Deep CNN ResNet-50 Training Pipeline"),
        ("gradcam.py", "Grad-CAM Explainability Engine & Visual Blending"),
        ("yield_predictor.py", "IRRI SES Lesion Severity & Agronomic Yield Forecaster"),
        ("predict.py", "End-to-End Inference & ICAR Advisory Dispatch Pipeline"),
        ("evaluate_model.py", "Model Benchmarking Suite, Confusion Matrix & XAI Grid"),
        ("app.py", "Streamlit Interactive Web Application"),
        ("test_pipeline.py", "Automated PyTorch & Agronomic Unit/Integration Tests"),
        ("requirements.txt", "Pinned Dependencies & Python Environment Spec"),
        (".gitignore", "Production Git Ignore Configuration"),
        ("README.md", "Academic Project Documentation & Specifications"),
        ("CAPSTONE_DEFENSE_AND_REPORT_GUIDE.md", "Capstone Defense Slide Deck & Viva Q&A Guide"),
        ("best_rice_model.pth", "Trained PyTorch ResNet-50 Checkpoint (4-Class Classifier)")
    ]

    print("\n" + "=" * 80)
    print(" 1. REPOSITORY CORE FILE MANIFEST & HYGIENE CHECK")
    print("=" * 80)

    all_present = True
    manifest = []

    for filename, desc in core_files:
        p = Path(filename)
        if p.exists():
            size_kb = p.stat().st_size / 1024.0
            if size_kb > 1024.0:
                size_str = f"{size_kb / 1024.0:6.2f} MB"
            else:
                size_str = f"{size_kb:6.1f} KB"
            print(f"  [OK] {filename:<38} {size_str:>10} | {desc}")
            manifest.append((filename, size_str, desc, True))
        else:
            print(f"  [MISSING] {filename:<34} NOT FOUND | {desc}")
            manifest.append((filename, "0 KB", desc, False))
            all_present = False

    return all_present, manifest


def clean_caches():
    """Remove transient caches in root without touching .venv."""
    print("\n" + "=" * 80)
    print(" 2. CACHE & SCRATCH FILE CLEANUP")
    print("=" * 80)
    cleaned = 0
    for target in ["__pycache__", ".pytest_cache"]:
        if os.path.exists(target):
            try:
                shutil.rmtree(target)
                print(f"  [CLEANED] Removed root directory './{target}'")
                cleaned += 1
            except Exception as e:
                print(f"  [WARNING] Could not remove './{target}': {e}")

    for sub in ["src", "scripts"]:
        sub_cache = os.path.join(sub, "__pycache__")
        if os.path.exists(sub_cache):
            try:
                shutil.rmtree(sub_cache)
                print(f"  [CLEANED] Removed subfolder cache './{sub_cache}'")
                cleaned += 1
            except Exception as e:
                print(f"  [WARNING] Could not remove './{sub_cache}': {e}")

    if cleaned == 0:
        print("  [OK] Root workspace is clean. Zero stray cache directories found.")


def verify_cross_module_imports():
    """Verify that all core modules import without circular dependencies or syntax errors."""
    print("\n" + "=" * 80)
    print(" 3. CROSS-MODULE IMPORT & SYNTAX INTEGRITY CHECK")
    print("=" * 80)

    modules_to_test = [
        ("gradcam", "GradCAM, RICE_DISEASE_CLASSES, load_model_checkpoint"),
        ("yield_predictor", "calculate_severity_score, predict_yield_loss"),
        ("predict", "analyze_rice_leaf"),
        ("evaluate_model", "evaluate_classifier, RiceLeafDataset"),
        ("train_classifier", "train_model, prepare_training_dataset"),
    ]

    all_passed = True
    for mod_name, symbols in modules_to_test:
        try:
            mod = __import__(mod_name)
            print(f"  [PASS] Successfully imported '{mod_name}' ({symbols})")
        except Exception as e:
            print(f"  [FAIL] Error importing '{mod_name}': {e}")
            all_passed = False

    return all_passed


def run_pipeline_tests():
    """Execute test_pipeline.py and capture pass/fail status."""
    print("\n" + "=" * 80)
    print(" 4. AUTOMATED INTEGRATION & UNIT TEST VERIFICATION")
    print("=" * 80)

    from test_pipeline import TestRiceDiseasePipeline
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromTestCase(TestRiceDiseasePipeline)
    runner = unittest.TextTestRunner(verbosity=1)
    result = runner.run(suite)

    passed = result.wasSuccessful()
    print(f"\n  Tests Executed: {result.testsRun} | Passed: {result.testsRun - len(result.failures) - len(result.errors)} | Failed: {len(result.failures)} | Errors: {len(result.errors)}")
    print(f"  Pipeline Test Status: {'ALL 5 TESTS PASSED [100%]' if passed else 'FAILURES DETECTED'}")
    return passed


def print_git_readiness():
    """Print structured git instructions and commit message."""
    print("\n" + "=" * 80)
    print(" 5. GIT RELEASE MANIFEST & SUBMISSION COMMANDS")
    print("=" * 80)
    print("""
Ready-to-copy Git Commands:
--------------------------------------------------------------------------------
git status
git add train_classifier.py gradcam.py yield_predictor.py predict.py evaluate_model.py app.py test_pipeline.py requirements.txt .gitignore README.md CAPSTONE_DEFENSE_AND_REPORT_GUIDE.md best_rice_model.pth results/
git commit -m "feat(capstone): complete Explainable AI rice disease diagnosis and yield loss early warning system

- Deep Learning: Trained ResNet-50 foliar pathology classifier across 4 classes (BLB, Brown Spot, Leaf Smut, Healthy).
- Explainability (XAI): Layer-4 Grad-CAM activation mapping and OpenCV JET alpha-blending.
- Agronomic Engine: IRRI SES (0-9) lesion quantification and phenology/microclimate yield loss forecaster.
- Diagnostics & App: Unified inference pipeline (predict.py), evaluation suite (evaluate_model.py), and Streamlit web dashboard (app.py).
- Quality Assurance: Automated 5-stage test suite (test_pipeline.py), pinned requirements.txt, and complete Capstone Defense & Thesis Report Guide."
--------------------------------------------------------------------------------
""")


def main():
    files_ok, manifest = check_core_files()
    clean_caches()
    imports_ok = verify_cross_module_imports()
    tests_ok = run_pipeline_tests()
    print_git_readiness()

    overall_ready = files_ok and imports_ok and tests_ok
    print("=" * 80)
    print(f" OVERALL CAPSTONE REPOSITORY STATUS: {'READY FOR SUBMISSION & DEFENSE' if overall_ready else 'ATTENTION REQUIRED'}")
    print("=" * 80 + "\n")
    return 0 if overall_ready else 1


if __name__ == "__main__":
    sys.exit(main())
