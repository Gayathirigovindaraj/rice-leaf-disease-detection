"""
Helper script to commit all files using dulwich.
"""

import sys
from dulwich import porcelain

def do_commit(message="Initial project commit with audit provenance and fixed learners"):
    repo_path = "d:/capstone"
    print(f"Staging all files in {repo_path}...")
    porcelain.add(repo_path)
    print("Committing...")
    commit_id = porcelain.commit(repo_path, message=message.encode("utf-8"), author=b"Researcher <researcher@example.com>")
    commit_hex = commit_id.decode("utf-8") if isinstance(commit_id, bytes) else str(commit_id)
    print(f"Commit successful! Commit Hash: {commit_hex}")
    return commit_hex

if __name__ == "__main__":
    msg = sys.argv[1] if len(sys.argv) > 1 else "Audit provenance and reproducibility checkpoint"
    do_commit(msg)
