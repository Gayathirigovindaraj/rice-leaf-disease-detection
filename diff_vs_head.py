"""
Print a short unified diff of every modified tracked file versus the last
commit (git.exe is not installed, so this uses dulwich).

Run from d:\\capstone:   python -u diff_vs_head.py
UNTESTED on your machine.
"""
import difflib
from dulwich import porcelain
from dulwich.repo import Repo
from dulwich.object_store import tree_lookup_path

MAX_LINES = 40

r = Repo(".")
tree = r[r.head()].tree
status = porcelain.status(".")
changed = [p.decode() if isinstance(p, bytes) else p for p in status.unstaged]
print(f"{len(changed)} modified/deleted files vs HEAD {r.head().decode()[:8]}")

for path in changed:
    key = path.replace("\\", "/").encode()
    try:
        _, sha = tree_lookup_path(r.object_store.__getitem__, tree, key)
        old = r[sha].data.decode("utf-8", errors="replace").splitlines()
    except KeyError:
        print(f"\n=== {path}: not found in HEAD ===")
        continue
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            new = f.read().splitlines()
    except FileNotFoundError:
        print(f"\n=== {path}: deleted in working tree ===")
        continue
    diff = list(difflib.unified_diff(old, new, "HEAD", "working",
                                     lineterm="", n=0))
    print(f"\n=== {path}: {len(diff)} diff lines ===")
    for line in diff[:MAX_LINES]:
        print(line)