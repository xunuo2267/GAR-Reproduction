"""D-011. Create one immutable Motor development export for PM-a and PM-b."""
import json
import platform
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import prepare_pt_a as pt
from src import pm_data as pm


MAIN_SHA = "2859959b27010d93ee7a12cb321dc10735bc8624660547c06126e05c2e80ec13"


def reference():
    """Read only signed metadata of the accepted PT-a export. Never open its y."""
    index = pt.OUTPUT / "SHA256.json"
    pt.require(pt.sha(index) == pm.pt_index_sha(), "PT-a reference index mismatch")
    hashes = json.loads(index.read_text(encoding="utf-8"))
    records = {}
    for name in ("data", "split", "preprocessing"):
        path = pt.OUTPUT / (name + "_manifest.json")
        pt.require(pt.sha(path) == hashes[path.name], "Modified PT-a " + name)
        records[name] = json.loads(path.read_text(encoding="utf-8"))
    meta = records["data"]
    pt.require(pt.sha(Path(pt.__file__)) == meta["preparation_script_sha256"]
               and pt.sha(pt.ROOT / "original/GAR/main.py") == MAIN_SHA
               and pt.sha(pt.ROOT / "original/GAR/utils.py") == meta["author_utils_sha256"],
               "Changed preparation helper or author target mapping")
    pt.require(pt.sha(pt.SOURCE) == pt.SOURCE_SHA == meta["source_sha256"],
               "Parkinson cache mismatch")
    return records, hashes


def main():
    output = pm.DEVELOPMENT
    pt.require(not output.exists(), "Existing output cannot be reused")
    ref, ref_hashes = reference()
    with np.load(str(pt.SOURCE), allow_pickle=False) as cache:
        pt.require(sorted(cache.files) == ["X", "ids", "y"], "Unexpected members")
        ids, raw = cache["ids"], cache["X"]
    pt.require(raw.shape == (pt.N, 19), "Unexpected X shape")
    dev = pt.development_ids(ids, pt.N, pt.SEALED)
    split = pt.split_records(ids, dev)
    x, preprocessing = pt.author_features(raw, dev)
    for name, record in (("split", split), ("preprocessing", preprocessing)):
        pt.require(dict(record, approval_id="D-009", batch="PT-a") == ref[name],
                   "Motor differs from PT-a " + name)
    pt.require(pt.digest(dev) == pm.PT_IDS_SHA and pt.digest(x) == pm.PT_X_SHA,
               "Development row order or X differs from PT-a")

    # main.py selects parkinson(target='motor') and utils.py selects unscaled y[:,0].
    with zipfile.ZipFile(str(pt.SOURCE)) as archive, pt.SOURCE.open("rb", buffering=0) as handle:
        y = pt.read_column(handle, archive.getinfo("y.npy"), pt.N, dev, column=0)
    pt.require(pt.sha(pt.SOURCE) == pt.SOURCE_SHA, "Source changed during preparation")
    arrays = {"ids.npy": dev, "x.npy": x, "y.npy": y}
    data = {k: ref["data"][k] for k in (
        "author_commit", "author_utils_sha256", "acquisition_date", "dictionary", "license",
        "limitation", "test_duplicate_check")}
    data.update(
        command=[sys.executable] + (["-B"] if sys.flags.dont_write_bytecode else []) + sys.argv,
        prepared_at=datetime.now().astimezone().isoformat(), python=platform.python_version(),
        numpy=np.__version__, preparation_script_sha256=pt.sha(Path(__file__)),
        helper_sha256=pt.sha(Path(pt.__file__)), loader_sha256=pt.sha(Path(pm.__file__)),
        author_main_sha256=MAIN_SHA, source=pt.SOURCE.relative_to(pt.ROOT).as_posix(),
        source_sha256=pt.SOURCE_SHA, source_bytes=pt.SOURCE.stat().st_size,
        target="parkinson-motor", column=0, units="Motor UPDRS points", rows=pt.N,
        features=19, target_columns_in_source=2, sealed_rows=pt.SEALED, development_rows=len(x),
        selection="Only y[ids[1175:], 0] read by byte offset. Opaque archive SHA covers entire "
                  "source. No held-out or Total labels selected, exported or evaluated.",
        reference_index_sha256=pm.pt_index_sha(),
        reference_check="Development X, ids, preprocessing and all five folds match PT-a.",
        development_unique_X=len(np.unique(x, axis=0)), development_unique_y=len(np.unique(y)),
        development_missing=0,
        arrays={name: dict(shape=list(a.shape), dtype=str(a.dtype), sha256_c_bytes=pt.digest(a))
                for name, a in arrays.items()})
    output.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name, array in arrays.items():
        path = output / name
        with path.open("xb") as handle:
            np.save(handle, array, allow_pickle=False)
        saved = np.load(str(path), allow_pickle=False)
        pt.require(saved.dtype == array.dtype and np.array_equal(saved, array),
                   "Output mismatch " + name)
        hashes[name] = pt.sha(path)
        if name in ("x.npy", "ids.npy"):
            pt.require(hashes[name] == ref_hashes[name], "PT-a file mismatch " + name)
    for name, record in (("data", data), ("split", split), ("preprocessing", preprocessing)):
        path = output / (name + "_manifest.json")
        pt.write_json(path, dict(record, approval_id="D-011", batch="PM-a"))
        hashes[path.name] = pt.sha(path)
    pt.write_json(output / "SHA256.json", hashes)
    print(output, pt.sha(output / "SHA256.json"))


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("Usage: python -B experiments/prepare_pm.py")
    from src import release_pins
    main()
    release_pins.freeze_export(pm.DEVELOPMENT, "PM")
