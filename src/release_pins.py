"""Fresh-run provenance. Never reuse date- or host-dependent historical approval hashes."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STABLE = {
    "PT": {
        "ids.npy": "97c7053e6f2c7076da3e7667b5efd69369943b800844efb4583936657f052e42",
        "preprocessing_manifest.json": "f16370435d5e2d028938bb8a1621eb1d0cc19d74c89ef45025480c4f60d4938c",
        "split_manifest.json": "02c4485e109e14835f64b1e45a7e71dc753b8b524a2acd1c63dbf8af553b69f0",
        "x.npy": "aec8dafc6786398c809c64e7575f13525ab7e69f1d9ff86ef5c51b895741cdd9",
        "y.npy": "22d81e646d8b0a791889c0414f5df9269dc90026dea0265de237958e56cef43e"
    },
    "PM": {
        "ids.npy": "97c7053e6f2c7076da3e7667b5efd69369943b800844efb4583936657f052e42",
        "preprocessing_manifest.json": "3950a559f2fbd9edd1ecb2df534e61a5546a505713f658c3bc7ffb44d2982c86",
        "split_manifest.json": "57e7821030f17398a4d0ac2a766194696e101c3361193b5c3baebc38ef678d66",
        "x.npy": "aec8dafc6786398c809c64e7575f13525ab7e69f1d9ff86ef5c51b895741cdd9",
        "y.npy": "8e66618dd648bbd116270f75fe71355ea64e2d513f57ed466332d37b7c53cfaa"
    }
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(path):
    """Exclusive write. A sidecar detects accidental changes, not hostile modification."""
    with path.with_name(path.name + ".sha256").open("x", encoding="ascii") as out:
        out.write(digest(path) + "\n")


def pinned(path):
    expected = path.with_name(path.name + ".sha256").read_text(encoding="ascii").strip()
    if expected != digest(path):
        raise ValueError("Generated artifact changed: " + str(path))
    return expected


def freeze_export(folder, name):
    index = folder / "SHA256.json"
    checks = json.loads(index.read_text("utf8"))
    if set(checks) != set(STABLE[name]) | {"data_manifest.json"}:
        raise ValueError("Unexpected development export")
    for key, value in checks.items():
        if digest(folder / key) != value or value != STABLE[name].get(key, value):
            raise ValueError("Export mismatch: " + key)
    freeze(index)


def export_pin(name):
    return pinned(ROOT / "results/A" / (name + "-a") / "paper5/development/SHA256.json")
