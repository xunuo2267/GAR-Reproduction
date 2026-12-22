"""D-009 isolated export. Training must use only SHA-pinned development files."""
import hashlib
import json
import platform
import struct
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "original/GAR/data/parkinson.npz"
OUTPUT = ROOT / "results/A/PT-a/paper5/development"
CALIBRATION_HASHES = {
    "ids": "4d9e1b6d50a59db572e402236c301acb890e93c10d29d3cb5956d4c77037d67d",
    "outer_train_indices": "0a9b011895b7cd47912bde01314f71ead90b5ff6ef565b74963ba6d910028b3a",
    "train_indices": "39c36b87d4bd34fdd2ffa4fde32f33135bed65570544ed115f5ac2330ee22694",
    "dev_indices": "c688962f7b26e2c538b27106cd698ff58bbee86bfd064fa4a79a4b3efb670b84",
    "test_indices": "ffbf7f91d76c147cf481b322212cf8a42061aa64f057f4a8b39275c089b3cca8",
    "train_y": "2911fd842a25a87991d850d7481df35503e1fdaabdd449f8776d056e5beab0c3",
    "dev_y": "7d668eb14433b1ed9d4a40a1ccc9080b369e7f1803c7338c4e11beceb3ba4d15"
}
N, SEALED = 5875, 1175
SOURCE_SHA = "a09dc1d53a115e61fec4eaa16950f501366bf11b769ecf2bd0328f4314e7f697"
SPLIT_SHA = "41ddcff698af46261abe45c846860a4745d6f618617f03d0da9e01d2ed0ceb00"
META_SHA = "358a63610d3a28c96568071e5325b68940b498d7ffb76a43cf815bbc3f669a21"
VAL_SHA = (
    "c688962f7b26e2c538b27106cd698ff58bbee86bfd064fa4a79a4b3efb670b84",
    "15fe361b6bcdcd491cb90972ef5ff54f5c09f7af7957249c87cd3be16d12de21",
    "831f29bed909279c930f43029cb8bde558da1392e0f9da7e90cba59dde3be907",
    "d24b86c17983d5a2741136b8b68339f7b331903bf443610739566f476e11bbb7",
    "5ba9ae24784886b94db22ae38177c2ba40d5fabe2e51903d54b20e90025aef6b",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def development_ids(ids, n, sealed):
    require(ids.dtype == np.int64 and ids.shape == (n,) and
            np.array_equal(np.sort(ids), np.arange(n)), "Invalid ids permutation")
    return ids[sealed:].copy()


def split_records(ids, development):
    """Indices in the manifests refer to original cache rows, in iteration order."""
    records = []
    for k in range(5):
        lo, hi = k * 940, (k + 1) * 940
        val = development[lo:hi]
        train = np.concatenate((development[:lo], development[hi:]))
        require(len(train) == 3760 and digest(val) == VAL_SHA[k],
                "Fold %d differs from PARKINSON_MAIN_PLAN" % k)
        records.append(dict(fold=k, validation_start=lo, validation_stop_exclusive=hi,
                            train_ids_sha256=digest(train), validation_ids_sha256=digest(val)))
    return dict(ids_sha256=digest(ids), outer_train_ids_sha256=digest(development),
                test_indices_sha256=digest(ids[:SEALED]), folds=records,
                rule="Fixed ids, first 1175 sealed, remaining 4700 in author order. "
                     "KFold(5, shuffle=False), 3760 train and 940 validation. No new seed.",
                index_digest="SHA-256 over contiguous little-endian int64 original row numbers",
                ids_provenance="Author cache. Permutation generation and subject grouping unverified.")


def read_column(file, member, n, rows, column):
    """Read selected scalars from this uncompressed Fortran-order NPY in the ZIP.

    Use the local header's own variable field lengths (including any ZIP64 extra).
    Neither NumPy's NPZ loader nor a buffered ZipExtFile should materialize all y.
    """
    require(member.compress_type == zipfile.ZIP_STORED and member.filename == "y.npy",
            "Expected a stored y.npy")
    require(column in (0, 1) and rows.ndim == 1 and rows.dtype == np.int64 and
            np.all((rows >= 0) & (rows < n)), "Invalid requested target or rows")
    file.seek(member.header_offset)
    header = file.read(30)
    require(header[:4] == b"PK\x03\x04", "Incorrect ZIP local header")
    name_bytes, extra_bytes = struct.unpack_from("<HH", header, 26)
    require(file.read(name_bytes) == b"y.npy", "Incorrect target member")
    file.seek(extra_bytes, 1)
    start = file.tell()
    require(np.lib.format.read_magic(file) == (1, 0), "Unexpected NPY version")
    shape, fortran, dtype = np.lib.format.read_array_header_1_0(file)
    data = file.tell()
    require(shape == (n, 2) and fortran and dtype == np.dtype("<f8")
            and data - start + n * 2 * dtype.itemsize == member.file_size,
            "Unexpected target layout")
    packed = bytearray()
    for row in rows:
        file.seek(data + (column * n + int(row)) * dtype.itemsize)
        packed.extend(file.read(dtype.itemsize))
    require(len(packed) == len(rows) * dtype.itemsize, "Short development target read")
    y = np.frombuffer(packed, dtype=dtype).astype(np.float32).reshape(-1, 1)
    require(np.isfinite(y).all(), "Invalid development labels")
    return y


def author_features(x, rows):
    require(x.dtype == np.float64 and x.flags.f_contiguous and np.isfinite(x).all(),
            "Unexpected X layout or values")
    mean, std = x.mean(axis=0), x.std(axis=0)
    require(np.isfinite(mean).all() and np.isfinite(std).all() and np.all(std > 0),
            "Invalid feature statistics")
    # Preserve author reduction layout, operation order and precision until indexing.
    dev = ((x - mean) / std)[rows].astype(np.float32)
    require(np.isfinite(dev).all(), "Invalid transformed features")
    return dev, dict(scope="All 5875 X rows including validation and sealed features",
                     risk="Feature statistics leak across splits. Author-compatible T only.",
                     formula="((X-X.mean(axis=0))/X.std(axis=0))[ids[1175:]].astype(float32)",
                     dtype="float64", order="F", ddof=0, mean=mean.tolist(), std=std.tolist(),
                     mean_sha256=digest(mean), std_sha256=digest(std), target_scaled=False)


def check_reference(ids, development, y):
    # The release retains array digests from the archived calibration metadata.
    for key, actual in (("ids", ids), ("outer_train_indices", development),
                        ("test_indices", ids[:SEALED]), ("train_indices", development[940:]),
                        ("dev_indices", development[:940]), ("train_y", y[940:]), ("dev_y", y[:940])):
        require(CALIBRATION_HASHES[key] == digest(actual), "Reference mismatch: " + key)


def write_json(path, value):
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, allow_nan=False, sort_keys=True, indent=2)
        handle.write("\n")


def main():
    require(not OUTPUT.exists(), "Existing output cannot be reused")
    require(sha(SOURCE) == SOURCE_SHA, "Parkinson cache mismatch")
    with np.load(str(SOURCE), allow_pickle=False) as cache:
        require(sorted(cache.files) == ["X", "ids", "y"], "Unexpected members")
        ids, raw = cache["ids"], cache["X"]
    require(raw.shape == (N, 19), "Unexpected X shape")
    development = development_ids(ids, N, SEALED)
    split = split_records(ids, development)
    with zipfile.ZipFile(str(SOURCE)) as archive, SOURCE.open("rb", buffering=0) as handle:
        y = read_column(handle, archive.getinfo("y.npy"), N, development, column=1)
    check_reference(ids, development, y)
    x, preprocessing = author_features(raw, development)
    require(sha(SOURCE) == SOURCE_SHA, "Source changed during preparation")
    distinct = len(np.unique(x, axis=0))
    require(distinct == len(x), "Unexpected duplicate development features")
    arrays = {"ids.npy": development, "x.npy": x, "y.npy": y}
    data = dict(
        command=[sys.executable] + (["-B"] if sys.flags.dont_write_bytecode else []) + sys.argv,
        prepared_at=datetime.now().astimezone().isoformat(), python=platform.python_version(),
        numpy=np.__version__, preparation_script_sha256=sha(Path(__file__)),
        author_commit="981c33cc589bd58559ea162b6cb7e4d42cbf3338",
        author_utils_sha256=sha(ROOT / "original/GAR/utils.py"),
        source=SOURCE.relative_to(ROOT).as_posix(), source_sha256=SOURCE_SHA,
        source_bytes=SOURCE.stat().st_size, acquisition_date=None,
        dictionary="https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring",
        license="Public UCI table CC BY 4.0. Cache provenance and redistribution unverified.",
        target="parkinson-total", column=1, units="Total UPDRS points", rows=N,
        features=19, target_columns_in_source=2, sealed_rows=SEALED, development_rows=len(x),
        selection="Only y[ids[1175:], 1] read by byte offset. Opaque archive SHA covers entire "
                  "source. No held-out or Motor labels selected, exported or evaluated.",
        reference_split_sha256=SPLIT_SHA, reference_metadata_sha256=META_SHA,
        reference_check="Development row order and unscaled Total float32 labels match fold 0",
        development_unique_X=distinct, development_unique_y=len(np.unique(y)),
        development_missing=0, test_duplicate_check="Not performed, test remains sealed",
        limitation="No verified subject/time mapping. Subject overlap across splits possible. "
                   "No inference to unseen patients or future visits.",
        arrays={name: dict(shape=list(a.shape), dtype=str(a.dtype), sha256_c_bytes=digest(a))
                for name, a in arrays.items()})
    OUTPUT.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name, a in arrays.items():
        with (OUTPUT / name).open("xb") as file:
            np.save(file, a, allow_pickle=False)
        check = np.load(str(OUTPUT / name), allow_pickle=False)
        require(a.dtype == check.dtype and np.array_equal(a, check), "Output mismatch " + name)
        hashes[name] = sha(OUTPUT / name)
    for name, record in (("data", data), ("split", split), ("preprocessing", preprocessing)):
        path = OUTPUT / (name + "_manifest.json")
        write_json(path, dict(record, approval_id="D-009", batch="PT-a"))
        hashes[path.name] = sha(path)
    write_json(OUTPUT / "SHA256.json", hashes)
    print(OUTPUT, sha(OUTPUT / "SHA256.json"))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    from src import release_pins
    main()
    release_pins.freeze_export(OUTPUT, "PT")
