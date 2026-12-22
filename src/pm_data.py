"""D-011. Both Motor training batches consume this development export only."""
import hashlib
import json
from pathlib import Path

import numpy as np


DEVELOPMENT = Path(__file__).resolve().parents[1] / "results/A/PM-a/paper5/development"
FILES = ("x.npy", "y.npy", "ids.npy", "data_manifest.json", "split_manifest.json",
         "preprocessing_manifest.json")
PT_INDEX_SHA = None  # overridden with an isolated reference by synthetic tests


def pt_index_sha():
    from src.release_pins import export_pin
    return PT_INDEX_SHA or export_pin("PT")



PT_X_SHA = "58c6effd305f78e22dde257ef761e43252cfc17a930184abd7e5c97b3e869e52"
PT_IDS_SHA = "0a9b011895b7cd47912bde01314f71ead90b5ff6ef565b74963ba6d910028b3a"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def load_development(cfg):
    """Return the same (x, y, info) schema as PT-a. No archive or PT data access."""
    index = DEVELOPMENT / "SHA256.json"
    if sha(index) != cfg["development_sha256"]:
        raise ValueError("Motor development export fingerprint mismatch")
    hashes = json.loads(index.read_text(encoding="utf-8"))
    if set(hashes) != set(FILES) or any(sha(DEVELOPMENT / f) != hashes[f] for f in FILES):
        raise ValueError("Invalid or altered Motor development export")
    data = json.loads((DEVELOPMENT / "data_manifest.json").read_text(encoding="utf-8"))
    target = ("parkinson-motor", 0, "Motor UPDRS points")
    if ((cfg["dataset"], cfg["target_index"], cfg["unit"]) != target
            or (data["target"], data["column"], data["units"]) != target
            or data["approval_id"] != "D-011" or data["batch"] != "PM-a"
            or data["reference_index_sha256"] != pt_index_sha()):
        raise ValueError("Motor target or development provenance mismatch")
    x, y, ids = [np.load(str(DEVELOPMENT / f), allow_pickle=False) for f in FILES[:3]]
    if (x.shape != (4700, 19) or y.shape != (4700, 1) or ids.shape != (4700,)
            or x.dtype != np.float32 or y.dtype != np.float32 or ids.dtype != np.int64
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or digest(ids) != PT_IDS_SHA or digest(x) != PT_X_SHA
            or digest(y) != data["arrays"]["y.npy"]["sha256_c_bytes"]):
        raise ValueError("Motor data dimensions, dtype, values or row identity changed")
    valid_hashes = [digest(part) for part in np.split(ids, 5)]
    if valid_hashes != cfg["validation_ids_sha256"]:
        raise ValueError("Motor fold assignments changed")
    return x, y, dict(x_sha256=digest(x), y_sha256=digest(y), x_shape=list(x.shape),
                      y_shape=list(y.shape), row_ids="Development positions in ids.npy order",
                      validation_ids_sha256=valid_hashes, ids_sha256=digest(ids),
                      preprocessing=cfg["preprocessing"], limitation=cfg["comparison_level"],
                      export_sha256=hashes, test_evaluated=False, target="Motor UPDRS (column 0)")
