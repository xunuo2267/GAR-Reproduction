"""Static check of a clean release; all scripts are parsed, never imported."""
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / "SHA256SUMS"
LOCAL_LINK = re.compile(r'!?\[[^\]\n]*\]\(([^)\n]+)\)')
ENTRY = re.compile(r'(?m)^python\s+(?:-[\w]+\s+|utf8\s+)*([\w./-]+\.py)\b')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def local(path, relative_to):
    target = (relative_to / unquote(path)).resolve()
    relative = target.relative_to(ROOT)
    require(target.exists(), target)
    cur = ROOT
    for name in relative.parts:
        require(name in {p.name for p in cur.iterdir()}, "case mismatch: " + str(relative))
        cur /= name
    return target


def inspect_text(data, name):
    s = data.decode("utf-8-sig")
    if name.endswith(".py"):
        compile(ast.parse(s, filename=name), name, "exec")
    if name.endswith(".json"):
        json.loads(s)
    if name.endswith(".jsonl"):
        for line in s.splitlines():
            json.loads(line)
    require(not re.search(r'(?i)(?:\b[A-Z]:[\\/](?!/)|/(?:home|Users)/[\w.-]+/|'
                          r'gh[pousr]_[\w]{25,}|github_pat_[\w]{30,}|sk-[\w-]{25,}|'
                          r'AKIA[A-Z0-9]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|'
                          r'[\w.+-]+@[\w.-]+\.[a-z]{2,}\b)', s), "review private material: " + name)
    return s


def main():
    counts = Counter()
    manifest = {}
    for row in INDEX.read_text(encoding="utf8").splitlines():
        checksum, name = row.split("  ", 1)
        require(name not in manifest, name)
        manifest[name] = checksum
    for name, expected in manifest.items():
        path = local(name, ROOT)
        data = path.read_bytes()
        require(hashlib.sha256(data).hexdigest() == expected, "SHA256 mismatch: " + name)
        counts["files"] += 1
        counts[path.suffix] += 1
        if path.suffix == ".zip":
            with ZipFile(path) as archive:
                require(archive.testzip() is None, name)
                for member in archive.namelist():
                    require(Path(member).suffix in (".csv", ".json"), member)
                    inspect_text(archive.read(member), member)
            continue
        if path.suffix == ".png":
            continue
        text = inspect_text(data, name)
        if path.suffix == ".md":
            for raw in LOCAL_LINK.findall(text):
                ref = urlsplit(raw.strip("<>"))
                if not ref.scheme and ref.path:
                    local(ref.path, path.parent)
                    counts["links"] += 1
            for script in ENTRY.findall(text):
                require(local(script, ROOT).is_file(), script)
                counts["documented CLI paths"] += 1
    print("OK", dict(counts))


if __name__ == "__main__":
    main()
