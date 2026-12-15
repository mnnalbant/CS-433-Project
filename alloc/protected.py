"""
Verify that the fixed (README/handout section 7) files, the validation suite and the baseline recipe are byte-identical
to the original starter, and list every other starter file that differs.

    python -m alloc.protected            # exit 1 if a protected or baseline file changed
"""

import os
import json
import hashlib

from alloc.spec import REPO_ROOT

HASHES = os.path.join(REPO_ROOT, "configs", "alloc", "starter_hashes.json")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def verify(root=REPO_ROOT):
    with open(HASHES) as f:
        ref = json.load(f)
    res = {}
    for group in ("protected", "baseline", "starter"):
        bad = []
        for rel, h in ref[group].items():
            p = os.path.join(root, rel)
            if not os.path.exists(p):
                bad.append((rel, "missing"))
            elif sha(p) != h:
                bad.append((rel, "modified"))
        res[group] = bad
    res["ok"] = not res["protected"] and not res["baseline"]
    return res


def main():
    r = verify()
    print(f"protected files (section 7 + data/val): {'all unchanged' if not r['protected'] else r['protected']}")
    print(f"baseline recipe files:                  {'all unchanged' if not r['baseline'] else r['baseline']}")
    print(f"other starter files changed:            {r['starter'] or 'none'}")
    raise SystemExit(0 if r["ok"] else 1)


if __name__ == "__main__":
    main()
