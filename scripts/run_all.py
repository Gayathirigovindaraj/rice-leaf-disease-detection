"""
Master Runner Script for RBSD Pipeline Analyses
Sequentially regenerates and confirms every experimental and audit result:
  1. verify_rf_tmax.py: Seasonal rainfall & Tmax verification (rbsd.csv vs NASA POWER)
  2. run_reproduction_500_seeds.py: 500-seed reproduction of Selvaraj et al. (2026)
  3. run_webb_wild_cluster_bootstrap.py: Webb 6-point wild cluster bootstrap on nested specs
  4. run_compact_f3_benchmark.py: Compact 17-feature F3 benchmark under S1 CV
  5. run_detrended_and_bootstrap_500.py: Within-block detrended skill & 500-rep bootstrap
  6. run_variance_decomp_and_residual_model.py: Nested variance decomposition & residuals
  7. run_three_tier_leakage.py: Three-tier leakage table for all models on F1 with CIs
  8. independent_check.py: Independent check of Stage 1 headline numbers
"""

import sys
import subprocess
import time

def run_script(script_path):
    print("\n" + "=" * 80)
    print(f"RUNNING: {script_path}")
    print("=" * 80)
    t0 = time.time()
    res = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
    dt = time.time() - t0
    
    if res.stdout:
        print(res.stdout)
    if res.returncode != 0:
        print(f"ERROR running {script_path} (exit code {res.returncode}):")
        if res.stderr:
            print(res.stderr)
        raise RuntimeError(f"Script failed: {script_path}")
    print(f"SUCCESS: {script_path} completed in {dt:.1f}s")

def main():
    print("=" * 80)
    print("STARTING COMPLETE MASTER EXECUTION (run_all.py)")
    print("=" * 80)
    
    scripts = [
        "scripts/compute_paper_windows_rainfall.py",
        "scripts/verify_rf_tmax.py",
        "scripts/print_block_boundaries.py",
        "scripts/run_reproduction_500_seeds.py",
        "scripts/run_webb_wild_cluster_bootstrap.py",
        "scripts/diagnose_delta_pdi_clustering.py",
        "scripts/run_delta_pdi_extended_battery.py",
        "scripts/run_delta_pdi_tests.py",
        "scripts/run_delta_pdi_fixed_effects.py",
        "scripts/run_rainfall_sensitivity.py",
        "scripts/run_compact_f3_benchmark.py",
        "scripts/run_detrended_and_bootstrap_500.py",
        "scripts/run_nested_tuning_and_original_stage.py",
        "scripts/independent_check.py",
        "scripts/run_single_learner_variance_decomp.py",
        "scripts/run_three_tier_leakage.py",
        "scripts/run_per_block_and_lobo_sensitivity.py",
        "scripts/run_date_alignment_cross_correlation.py",
        "src/analysis.py",
        "scripts/compare_check.py",
        "scripts/build_paper_tables.py",
        "scripts/stamp_provenance_and_metadata.py"
    ]
    
    start_all = time.time()
    for s in scripts:
        run_script(s)
        
    total_time = time.time() - start_all
    print("\n" + "=" * 80)
    print(f"ALL PIPELINE SCRIPTS COMPLETED SUCCESSFULLY IN {total_time:.1f}s!")
    print("=" * 80)

if __name__ == "__main__":
    main()
