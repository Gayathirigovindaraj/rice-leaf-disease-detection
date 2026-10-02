"""
Commit everything and (re)create the stage1-frozen tag using dulwich
(git.exe is not installed on this machine).  Run from d:\\capstone:

    python -u freeze_stage1.py

Before running: delete the files you do not want frozen (hand-edited
results/nested_tuning_m1_m2_m3_table.csv and .json, old placeholder
Phase 6 outputs).  Review the printed status before trusting the result.
UNTESTED on your machine: check the final printout.
"""
import os
from dulwich import porcelain
from dulwich.repo import Repo

REPO = "."
AUTHOR = b"mailt <mailt@localhost>"
TAG = b"stage1-frozen"
MESSAGE = b"Stage 1 freeze: verified independent check and phase 6 scenarios"


def keep(path):
    p = path.replace("\\", "/")
    return "__pycache__" not in p and not p.endswith(".pyc")


def main():
    r = Repo(REPO)
    old_head = r.head().decode()
    print("HEAD before :", old_head)

    st = porcelain.status(REPO)
    unstaged = [p.decode() if isinstance(p, bytes) else p for p in st.unstaged]
    untracked = [p.decode() if isinstance(p, bytes) else p for p in st.untracked]
    print(f"modified/deleted: {len(unstaged)}   untracked: {len(untracked)}")

    to_add, to_remove = [], []
    for p in unstaged + untracked:
        if not keep(p):
            continue
        (to_add if os.path.exists(p) else to_remove).append(p)

    if to_add:
        porcelain.add(REPO, paths=to_add)
    if to_remove:
        porcelain.remove(REPO, paths=to_remove)
    print(f"added {len(to_add)} files, removed {len(to_remove)} deleted files")

    sha = porcelain.commit(REPO, message=MESSAGE, author=AUTHOR,
                           committer=AUTHOR)
    new_head = sha.decode() if isinstance(sha, bytes) else str(sha)
    print("new commit  :", new_head)
    if new_head == old_head:
        print("WARNING: commit hash did not change; nothing was committed.")

    try:
        porcelain.tag_delete(REPO, TAG)
    except Exception as e:  # tag may not exist
        print("tag_delete:", e)
    porcelain.tag_create(REPO, TAG, author=AUTHOR,
                         message=b"Stage 1 frozen after independent "
                                 b"verification", annotated=True)

    r = Repo(REPO)
    peeled = r.get_peeled(b"refs/tags/" + TAG).decode()
    print("HEAD after  :", r.head().decode())
    print("tag", TAG.decode(), "-> commit", peeled)
    print("tag matches new HEAD:", peeled == r.head().decode())

    st = porcelain.status(REPO)
    left = [p for p in
            [x.decode() if isinstance(x, bytes) else x
             for x in list(st.unstaged) + list(st.untracked)] if keep(p)]
    print("files still uncommitted:", left if left else "none")


if __name__ == "__main__":
    main()