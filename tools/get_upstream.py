"""Extract exact Git blobs. Refuse to replace any existing working tree."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

BASE = Path(__file__).resolve().parents[1]
SPEC = json.loads(Path(__file__).with_name("upstream.json").read_text(encoding="utf8"))
URL = "https://github.com/DixianZhu/GAR.git"
OUT = BASE / "original/GAR"


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def verify(root):
    for name, info in SPEC["files"].items():
        source = root / name
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != info["expected"]:
            raise SystemExit("Missing or changed file: " + name)
    print("OK", SPEC["commit"], len(SPEC["files"]), "files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    pick = parser.add_mutually_exclusive_group()
    pick.add_argument("--repo", type=Path, help="read from an existing local Git repository")
    pick.add_argument("--check", action="store_true", help="only check local hashes")
    args = parser.parse_args()
    if args.check or OUT.exists():
        return verify(OUT)
    OUT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(OUT.parent)) as tmp:
        repo = args.repo or Path(tmp) / "git"
        if not args.repo:
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            git(repo, "fetch", "--no-tags", "--depth=1", URL, SPEC["commit"])
        folder = Path(tmp) / "stage"
        for name, info in SPEC["files"].items():
            blob = git(repo, "cat-file", "blob", SPEC["commit"] + ":" + name)
            if hashlib.sha256(blob).hexdigest() != info["upstream"]:
                raise SystemExit("Unexpected upstream object: " + name)
            dest = folder / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(blob)
        verify(folder)
        folder.rename(OUT)


if __name__ == "__main__":
    main()
