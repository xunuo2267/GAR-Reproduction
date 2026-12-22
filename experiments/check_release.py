"""Read-only December release checks. No NPZ unpacking, optimizer steps or model calls."""
import argparse
import ast
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CONFIGS = {
    "ccs_paper5": "3d1a5a719439e87bfbc690cb3be395a1333ef3ba348cf6ca955bef50a7f58985",
    "ccs_six": "f11f5b5dd4c2ef5a2b94239f27d857e460b2adbd86f906aacc270fc524d79da8",
    "ccs_table1": "62cf82f7a1e7bca0cbb631a746370ef77f1e1050e29dda1f92f387f5b3ce05f3",
    "pt_a": "fa66768bcfef78bbbd3b781b3f11d0264e2b9edc5a9989ebd53f10b14661247e",
    "pt_b": "153eff00a2ed304e8f5f351a4bca028f3753d29ccfb5e3bf798f8e759fbf50f5",
    "pm_a": "9ff0ded8b12e013ddca7f0b40e0e22bb6d658ca0a263d1b560719404adb18eda",
    "pm_b": "cb0796fb6776a01233e74287f9bd39cb6a85ccb3617250bb451068c0caa5283c",
    "local_jobs/PM-b": "9a3f83bac3181af38f0308401d04d9c6a5749f9066f1e6dab1cf7f593c2e7bcf",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def check_hash(name, expected):
    path = ROOT / name
    check(path.is_file(), "Missing " + name)
    check(hashlib.sha256(path.read_bytes()).hexdigest() == expected,
          "SHA256 mismatch (check version and line endings): " + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", action="store_true",
                        help="Check the fixed GAR sources, notebook and both cache archives, then import entry points")
    args = parser.parse_args()
    sources = [p for part in ("tests", "src", "experiments") for p in (ROOT / part).glob("*.py")]
    for source in sources:
        tree = ast.parse(source.read_text("utf-8-sig"), filename=str(source))
        compile(tree, str(source), "exec")
    grids = {}
    for name, expected in CONFIGS.items():
        rel = "configs/" + name + ".json"
        check_hash(rel, expected)
        cfg = json.loads((ROOT / rel).read_text("utf8"))
        if name in ("ccs_table1", "local_jobs/PM-b"):
            continue
        n = len(cfg["methods"])
        params = cfg["parameters"]
        check(n in (3, 6) and set(params) == set(cfg["methods"]) and
              all(len(values) == 3 for values in params.values()) and
              (len(cfg["learning_rates"]), len(cfg["weight_decays"]), cfg["seed"], cfg["folds"],
               cfg["batch_size"], cfg["epochs"]) == (5, 3, 123, 5, 256, 100), rel)
        grids[name] = cfg
    print("Syntax OK:", len(sources), "files | config SHA256 OK:", len(CONFIGS), "| grids:", len(grids))
    for package in ("torch", "numpy", "scipy", "sklearn", "psutil"):
        module = importlib.import_module(package)
        print(package, module.__version__)
    check(shutil.which("git"), "Git executable missing from PATH")
    print("Python", sys.version.split()[0])
    if not args.upstream:
        print("Upstream files and imports skipped. Use --upstream after obtaining original/GAR.")
        return

    expected = dict(grids["pt_a"]["author_sha256"])
    expected.update({
        "original/GAR/GAR-analysis.ipynb": "54d042a4df25d3dcee5b461869d43999ca480faa7c6697b35c738e53e91518b7",
        "original/GAR/data/CCS.npz": "e8199924628f3f4502f0a48955d4619bb836d7d1c35b982e2da478b65d84caae",
        "original/GAR/data/parkinson.npz": "a09dc1d53a115e61fec4eaa16950f501366bf11b769ecf2bd0328f4314e7f697",
    })
    for name, value in expected.items():
        check_hash(name, value)
    from src import ccs_batch as b, pm_batch as pm, pt_batch as pt
    pt.check_environment(dict(python=sys.version, torch=b.torch.__version__, numpy=b.np.__version__,
                              scipy=b.scipy.__version__, sklearn=b.sklearn.__version__,
                              source_sha256=expected))
    for name, cfg in grids.items():
        tasks = b.tasks(cfg)
        check(len({t["task_id"] for t in tasks}) == len(tasks) == len(cfg["methods"]) * 225 and
              Counter(t["method"] for t in tasks) == {s: 225 for s in cfg["methods"]}, name)
        print(name, len(tasks), "planned fits")
    b.source_manifest(True)
    pm.source_manifest()
    for entry in ("run_ccs_paper5", "run_ccs_six", "audit_ccs_run", "verify_ccs_selection", "ccs_final",
                  "prepare_pt_a", "run_pt_a", "run_pt_b", "audit_pt_a", "audit_pt_b", "merge_pt_total",
                  "prepare_pm", "run_pm", "audit_pm", "audit_pm_b", "merge_pm", "compare_parkinson"):
        importlib.import_module("experiments." + entry)
    print("Upstream SHA256, historical environment gate, task IDs, source manifests and 17 imports OK")


if __name__ == "__main__":
    main()
