"""
Helper script to commit all files and create git tags using dulwich.
"""

import sys
from dulwich import porcelain
from dulwich.repo import Repo

def do_commit_and_tag(
    message="stage1-frozen: freeze econometric audits, date alignment, and core specifications",
    tag_name="stage1-frozen"
):
    repo_path = "d:/capstone"
    print(f"Staging all files in {repo_path}...")
    porcelain.add(repo_path)
    print("Committing...")
    commit_id = porcelain.commit(
        repo_path, 
        message=message.encode("utf-8"), 
        author=b"Researcher <researcher@example.com>"
    )
    commit_hex = commit_id.decode("utf-8") if isinstance(commit_id, bytes) else str(commit_id)
    print(f"Commit successful! Commit Hash: {commit_hex}")
    
    if tag_name:
        repo = Repo(repo_path)
        tag_ref = b"refs/tags/" + tag_name.encode("utf-8")
        repo.refs[tag_ref] = commit_id if isinstance(commit_id, bytes) else commit_id.encode("utf-8")
        print(f"Successfully created tag: {tag_name} -> {commit_hex}")
        
    return commit_hex

if __name__ == "__main__":
    msg = sys.argv[1] if len(sys.argv) > 1 else "stage1-frozen: freeze econometric audits, date alignment, and core specifications"
    tag = sys.argv[2] if len(sys.argv) > 2 else "stage1-frozen"
    do_commit_and_tag(msg, tag)
