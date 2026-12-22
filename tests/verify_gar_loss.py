"""Independent numerical/gradient checks for the pinned author's GAR loss."""

import hashlib
import json
import math
import sys
import time
import uuid
import warnings
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "original" / "GAR" / "loss.py"
OUT = ROOT / "results" / "a0"
EPS = 1e-7
sys.path.insert(0, str(SOURCE.parent))
from loss import GAR  # noqa: E402


def independent_components(pred, truth):
    """Covariance identity, separate from author's elementwise expression."""
    n = pred.shape[0]
    pc = pred - pred.mean(dim=0)
    tc = truth - truth.mean(dim=0)
    vp = pc.square().mean(dim=0)
    vt = tc.square().mean(dim=0)
    cov = (pc * tc).mean(dim=0)
    sp = torch.sqrt(pc.square().sum(dim=0) / (n - 1)).clamp(min=EPS)
    st = torch.sqrt(tc.square().sum(dim=0) / (n - 1)).clamp(min=EPS)
    a = (0.5 * (vp / sp.square() + vt / st.square() - 2 * cov / (sp * st))).mean() + EPS
    b = (pred - truth).abs().mean() + EPS
    c = (0.5 * (vp + vt - 2 * cov)).mean() + EPS
    return a, b, c, sp, st


def author_component_path(pred, truth):
    """Expose the three expressions printed in loss.py:22-32 for comparison."""
    ps = torch.clip(pred.std(dim=0), min=EPS)
    ts = torch.clip(truth.std(dim=0), min=EPS)
    pm, tm = pred.mean(dim=0), truth.mean(dim=0)
    pearson = (((pred - pm) / ps - (truth - tm) / ts).square() / 2).mean() + EPS
    mae = (pred - truth).abs().mean() + EPS
    covariance = (((pred - pm) - (truth - tm)).square() / 2).mean() + EPS
    return pearson, mae, covariance


def reference_aggregates(components, alpha):
    logs = torch.stack([value.log() for value in components])
    unscaled = alpha * (torch.logsumexp(logs / alpha, dim=0) - math.log(3.0))
    if alpha < 1:
        factor = torch.stack(components).max().detach()
    elif alpha > 1:
        factor = torch.stack(components).min().detach()
    else:
        factor = torch.ones_like(unscaled)
    return unscaled - factor.log(), unscaled, factor


def official(alpha, pred, truth):
    return GAR(alpha=alpha, version="GAR", device=torch.device("cpu"))(pred, truth)


def finite_difference(alpha, pred, truth, h=1e-6, forward=False):
    """Finite difference of the equivalent unscaled objective."""
    def target(value):
        if forward:
            return official(alpha, value, truth)
        a, b, c, _, _ = independent_components(value, truth)
        return reference_aggregates((a, b, c), alpha)[1]

    out = torch.empty_like(pred)
    for index in range(pred.numel()):
        plus = pred.detach().clone()
        minus = pred.detach().clone()
        plus.view(-1)[index] += h
        minus.view(-1)[index] -= h
        out.view(-1)[index] = (target(plus) - target(minus)) / (2 * h)
    return out


def run_regular(name, values, targets, alpha):
    pred = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    truth = torch.tensor(targets, dtype=torch.float64)
    a, b, c, sp, st = independent_components(pred, truth)
    official_components = author_component_path(pred, truth)
    component_diffs = [float((left - right).abs()) for left, right in zip((a, b, c), official_components)]
    scaled_ref, unscaled_ref, factor = reference_aggregates((a, b, c), alpha)
    result = official(alpha, pred, truth)
    gradient = torch.autograd.grad(result, pred, retain_graph=True)[0]
    scaled_gradient = torch.autograd.grad(scaled_ref, pred, retain_graph=True)[0]
    unscaled_gradient = torch.autograd.grad(unscaled_ref, pred)[0]
    numerical_gradient = finite_difference(alpha, pred, truth)
    direct = float((gradient - finite_difference(alpha, pred, truth, forward=True)).abs().max())
    value_diff = float((result - scaled_ref).abs())
    scaled_grad_diff = float((gradient - scaled_gradient).abs().max())
    unscaled_grad_diff = float((gradient - unscaled_gradient).abs().max())
    finite_diff = float((gradient - numerical_gradient).abs().max())
    sample_std_pred = torch.std(pred.detach(), dim=0, unbiased=True).clamp(min=EPS)
    sample_std_truth = torch.std(truth, dim=0, unbiased=True).clamp(min=EPS)
    std_diff = max(float((sp.detach() - sample_std_pred).abs().max()),
                   float((st.detach() - sample_std_truth).abs().max()))
    passed = (max(component_diffs) < 1e-9 and value_diff < 1e-9 and scaled_grad_diff < 1e-8 and
              unscaled_grad_diff < 1e-8 and finite_diff < 2e-4 and
              std_diff < 1e-12 and bool(torch.isfinite(gradient).all()))
    return {"case": name, "alpha": alpha, "shape": list(pred.shape),
            "components": {"pearson": float(a), "mae": float(b), "centered_covariance": float(c)},
            "component_abs_diffs": {"pearson": component_diffs[0], "mae": component_diffs[1],
                                    "centered_covariance": component_diffs[2]},
            "factor_detached_value": float(factor), "official_value": float(result),
            "reference_scaled_value": float(scaled_ref),
            "max_value_abs_diff": value_diff, "max_scaled_grad_abs_diff": scaled_grad_diff,
            "max_unscaled_grad_abs_diff": unscaled_grad_diff,
            "max_forward_finite_difference_abs_diff": direct,
            "max_unscaled_finite_difference_abs_diff": finite_diff,
            "max_unbiased_std_abs_diff": std_diff, "passed": passed}


def safe_number(value):
    value = float(value)
    return value if math.isfinite(value) else repr(value)


def run_boundary(name, values, targets, alpha):
    pred = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    truth = torch.tensor(targets, dtype=torch.float64)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        try:
            pred_std = torch.std(pred, dim=0, unbiased=True)
            truth_std = torch.std(truth, dim=0, unbiased=True)
            value = official(alpha, pred, truth)
            gradient = torch.autograd.grad(value, pred, allow_unused=True)[0]
            return {"case": name, "alpha": alpha, "shape": list(pred.shape),
                    "sample_std_pred": [safe_number(x) for x in pred_std],
                    "sample_std_truth": [safe_number(x) for x in truth_std],
                    "clipped_std_pred": [safe_number(x) for x in pred_std.clamp(min=EPS)],
                    "clipped_std_truth": [safe_number(x) for x in truth_std.clamp(min=EPS)],
                    "loss": safe_number(value),
                    "loss_finite": bool(torch.isfinite(value)),
                    "gradient_finite": bool(torch.isfinite(gradient).all()) if gradient is not None else None,
                    "gradient": [safe_number(x) for x in gradient.reshape(-1)] if gradient is not None else None,
                    "warnings": [str(w.message) for w in seen]}
        except Exception as error:
            return {"case": name, "alpha": alpha, "shape": list(pred.shape),
                    "exception": type(error).__name__ + ": " + str(error),
                    "warnings": [str(w.message) for w in seen]}


def main():
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    run = OUT / ("gar_loss_" + time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    run.mkdir(exist_ok=False)
    regular_cases = {
        "single_target_n4": ([[0.2], [1.3], [-0.6], [2.0]], [[0.8], [-0.4], [1.7], [0.1]]),
        "small_batch_n2": ([[0.2], [1.3]], [[0.8], [-0.4]]),
        "multi_target_n4": ([[0.2, 1.4], [1.3, -0.3], [-0.6, 2.1], [2.0, 0.5]],
                            [[0.8, -0.1], [-0.4, 1.7], [1.7, 0.6], [0.1, 2.0]]),
    }
    boundary_cases = {
        "constant_prediction": ([[1.0], [1.0], [1.0], [1.0]], [[0.0], [0.4], [1.2], [2.0]]),
        "constant_truth": ([[0.1], [0.5], [1.4], [2.0]], [[1.0], [1.0], [1.0], [1.0]]),
        "both_constant": ([[1.0], [1.0], [1.0], [1.0]], [[1.0], [1.0], [1.0], [1.0]]),
        "exact_match_mae_kink": ([[0.1], [0.5], [1.4], [2.0]], [[0.1], [0.5], [1.4], [2.0]]),
        "single_sample": ([[0.2]], [[0.8]]),
        "multi_target_one_constant_column": ([[1.0, 0.2], [1.0, 1.3], [1.0, -0.6], [1.0, 2.0]],
                                             [[0.0, 0.8], [0.4, -0.4], [1.2, 1.7], [2.0, 0.1]]),
    }
    regular = [run_regular(name, *case, alpha) for name, case in regular_cases.items()
               for alpha in (0.1, 1.0, 10.0)]
    boundaries = [run_boundary(name, *case, alpha) for name, case in boundary_cases.items()
                  for alpha in (0.1, 1.0, 10.0)]
    report = {"status": "passed" if all(x["passed"] for x in regular) else "failed",
              "scope": "A0 only, artificial CPU float64 tensors; no dataset or training access",
              "torch_version": torch.__version__, "source": str(SOURCE),
              "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
              "eps": EPS, "sample_std": "unbiased n-1, clamp min 1e-7",
              "finite_difference_target": "unscaled log aggregation; rescaled forward has stop-gradient factor",
              "regular_cases": regular, "boundary_observations": boundaries}
    path = run / "report.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("A0_STATUS=" + report["status"])
    print("A0_REPORT=" + str(path))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
