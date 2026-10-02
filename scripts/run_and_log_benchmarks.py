"""
Master execution runner to:
1. Delete manually written files.
2. Ensure logs/ directory exists.
3. Run each pipeline benchmark script, capturing raw stdout to logs/<script>.log.
4. Compute and display SHA256 and mtime for each result file and its producing script.
5. Re-run provenance stamp, update git commit, and recreate stage1-frozen tag.
"""

import hashlib
import os
import subprocess
import sys
import time
from dulwich import porcelain
from dulwich.repo import Repo


def get_file_hash_and_mtime(filepath):
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    sha256 = h.hexdigest()
    mtime = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(filepath)))
    return sha256, mtime


def main():
    print("=" * 80)
    print("STEP 1: CLEANING UP MANUALLY WRITTEN RESULTS FILES")
    print("=" * 80)
    manual_files = [
        "results/date_alignment_cross_correlation_table.csv",
        "results/date_alignment_power_rainfall_regression_table.csv",
        "results/date_alignment_and_power_rainfall_summary.json",
        "results/m2_vs_m3_paired_block_table.csv",
        "results/no_2019_nested_tuning_table.csv",
        "results/no_2019_specs_3_to_5_tmax_table.csv",
        "results/xgb_f1_s1_reconciliation.md"
    ]
    for mf in manual_files:
        if os.path.exists(mf):
            os.remove(mf)
            print(f"Deleted manually written file: {mf}")
            
    os.makedirs("logs", exist_ok=True)
    print("Confirmed directory: logs/")
    
    scripts_to_run = [
        ("scripts/run_webb_wild_cluster_bootstrap.py", "logs/run_webb_wild_cluster_bootstrap.log"),
        ("scripts/diagnose_delta_pdi_clustering.py", "logs/diagnose_delta_pdi_clustering.log"),
        ("scripts/run_date_alignment_cross_correlation.py", "logs/run_date_alignment_cross_correlation.log"),
        ("scripts/run_nested_tuning_and_original_stage.py", "logs/run_nested_tuning_and_original_stage.log"),
        ("scripts/run_three_tier_leakage.py", "logs/run_three_tier_leakage.log"),
        ("src/analysis.py", "logs/analysis.log"),
        ("scripts/stamp_provenance_and_metadata.py", "logs/stamp_provenance_and_metadata.log")
    ]
    
    print("\n" + "=" * 80)
    print("STEP 2: RUNNING SCRIPTS AND CAPTURING STDOUT TO logs/<script>.log")
    print("=" * 80)
    
    execution_times = {}
    for script_path, log_path in scripts_to_run:
        print(f"\n---> Executing: {script_path} ...", flush=True)
        t0 = time.time()
        res = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
        dt = time.time() - t0
        execution_times[script_path] = dt
        
        # Write log
        with open(log_path, "w", encoding="utf-8") as f_log:
            f_log.write(res.stdout)
            if res.stderr:
                f_log.write("\n--- STDERR ---\n")
                f_log.write(res.stderr)
                
        print(f"     Finished in {dt:.1f}s (Exit code {res.returncode}) -> Log saved to {log_path}")
        if res.returncode != 0:
            print(f"ERROR running {script_path}:")
            print(res.stderr)
            sys.exit(res.returncode)
            
    print("\n" + "=" * 80)
    print("STEP 3: FILE PROVENANCE AUDIT (SHA256, MTIME, PRODUCING SCRIPT)")
    print("=" * 80)
    
    provenance_map = [
        ("results/webb_wild_cluster_bootstrap_table.csv", "scripts/run_webb_wild_cluster_bootstrap.py"),
        ("results/tmax_nested_specs_table.csv", "scripts/run_webb_wild_cluster_bootstrap.py"),
        ("results/delta_pdi_clustering_diagnosis.json", "scripts/diagnose_delta_pdi_clustering.py"),
        ("results/date_alignment_cross_correlation_table.csv", "scripts/run_date_alignment_cross_correlation.py"),
        ("results/date_alignment_power_rainfall_regression_table.csv", "scripts/run_date_alignment_cross_correlation.py"),
        ("results/date_alignment_and_power_rainfall_summary.json", "scripts/run_date_alignment_cross_correlation.py"),
        ("results/nested_tuning_m1_m2_m3_table.csv", "scripts/run_nested_tuning_and_original_stage.py"),
        ("results/nested_tuning_m1_m2_m3_details.json", "scripts/run_nested_tuning_and_original_stage.py"),
        ("results/m2_vs_m3_paired_block_table.csv", "scripts/run_nested_tuning_and_original_stage.py"),
        ("results/no_2019_nested_tuning_table.csv", "scripts/run_nested_tuning_and_original_stage.py"),
        ("results/no_2019_specs_3_to_5_tmax_table.csv", "scripts/run_nested_tuning_and_original_stage.py"),
        ("results/three_tier_leakage_table.csv", "scripts/run_three_tier_leakage.py"),
        ("results/three_tier_leakage_with_ci.json", "scripts/run_three_tier_leakage.py"),
        ("results/phase5_sign_test_summary.md", "src/analysis.py"),
        ("results/fig3_ale_tmax_f1_vs_f3.png", "src/analysis.py"),
        ("results/fig4_tmax_nested_coefficients.png", "src/analysis.py"),
        ("results/provenance_and_audit_manifest.json", "scripts/stamp_provenance_and_metadata.py")
    ]
    
    audit_rows = []
    for res_file, gen_script in provenance_map:
        if os.path.exists(res_file):
            r_sha, r_mtime = get_file_hash_and_mtime(res_file)
            s_sha, s_mtime = get_file_hash_and_mtime(gen_script)
            audit_rows.append({
                "result_file": res_file,
                "result_sha256": r_sha[:16] + "...",
                "result_mtime": r_mtime,
                "producing_script": gen_script,
                "script_mtime": s_mtime
            })
        else:
            audit_rows.append({
                "result_file": res_file,
                "result_sha256": "MISSING",
                "result_mtime": "MISSING",
                "producing_script": gen_script,
                "script_mtime": "N/A"
            })
            
    df_audit = pd.DataFrame(audit_rows)
    print(df_audit.to_string(index=False))
    df_audit.to_csv("results/provenance_file_audit_table.csv", index=False)
    
    print("\n" + "=" * 80)
    print("STEP 4: GIT COMMIT AND STAGE1-FROZEN TAG RECREATION")
    print("=" * 80)
    repo_path = "d:/capstone"
    repo = Repo(repo_path)
    
    # Delete existing stage1-frozen tag if present
    tag_ref = b"refs/tags/stage1-frozen"
    if tag_ref in repo.refs:
        del repo.refs[tag_ref]
        print("Deleted existing premature stage1-frozen tag.")
        
    print(f"Staging all files in {repo_path}...")
    porcelain.add(repo_path)
    print("Committing verified benchmark checkpoint...")
    commit_id = porcelain.commit(
        repo_path,
        message=b"stage1-frozen: verified script executions, raw logs, and econometric audits",
        author=b"Researcher <researcher@example.com>"
    )
    commit_hex = commit_id.decode("utf-8") if isinstance(commit_id, bytes) else str(commit_id)
    print(f"Commit successful! Verified Commit: {commit_hex}")
    
    # Recreate tag at verified commit
    repo.refs[tag_ref] = commit_id if isinstance(commit_id, bytes) else commit_id.encode("utf-8")
    print(f"Recreated tag: stage1-frozen -> {commit_hex}")
    
    # Display git log -1 and git tag
    print("\n--- GIT LOG -1 ---")
    porcelain.log(repo_path, max_entries=1)
    print("\n--- GIT TAGS ---")
    tags = porcelain.tag_list(repo_path)
    print([t.decode("utf-8") if isinstance(t, bytes) else str(t) for t in tags])
    
    print("\n" + "=" * 80)
    print("MASTER EXECUTION AND LOGGING COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    main()
