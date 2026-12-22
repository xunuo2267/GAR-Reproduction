"""EXP-005 Stage C: read-only predictions, curves, and checkpoint gradients."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.ccs_stage_b import train as frozen
from experiments.robust_gar.robust_gar import gar_components, gar_objectives, kl_weights
from experiments.robust_gar.phase2b_scale_gar.scale_gar import scale_components
from experiments.robust_gar.phase2b_scale_gar.calibrate import fixed_training_batches

HERE = Path(__file__).resolve().parent
STAGE_B = HERE.parent / "ccs_stage_b"
STAGE_A = HERE.parent / "ccs_stage_a"
RESULTS = STAGE_B / "results"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def vec_norm(tensors) -> float:
    return math.sqrt(sum(float(t.detach().double().square().sum()) for t in tensors))


def flat(tensors) -> torch.Tensor:
    return torch.cat([t.detach().double().reshape(-1) for t in tensors])


def load_checkpoint(path):
    return torch.load(str(path), map_location="cpu")


def predict(model, x):
    model.eval()
    with torch.no_grad():
        pred, _ = model(torch.from_numpy(x))
    return pred.numpy().reshape(-1).astype(np.float64)


def stats(values):
    x = np.asarray(values, dtype=np.float64).reshape(-1)
    return {"mean":float(x.mean()), "population_std":float(x.std(ddof=0)),
            "median":float(np.median(x)), "min":float(x.min()), "max":float(x.max())}


def gradient_probe(model, group, method):
    """Single fixed training batch, no optimizer or parameter mutation."""
    model.train()
    batch = fixed_training_batches(len(group["train_indices"]), seed=11)[0]
    x = torch.from_numpy(group["train_x"][batch])
    y = torch.from_numpy(group["train_y"][batch])
    before = [p.detach().clone() for p in model.parameters()]
    prediction, _ = model(x)
    delta = float(group["gamma_row"]["huber_delta"])
    gamma = float(group["gamma_row"]["gamma_preflight"])
    if method == "Scale-GAR":
        components = scale_components(prediction, y, gamma)
    else:
        components, _ = gar_components(prediction, y, method, delta)
    scaled, full = gar_objectives(components, alpha=0.2)
    weights = kl_weights(components, alpha=0.2)
    params = list(model.parameters())
    raw = []
    weighted = []
    names = ("pearson", "mae", "rdiff")
    out = {"parameter_norm":vec_norm(params),
           "scaled_objective":float(scaled.detach()),
           "full_kl_objective":float(full.detach()),
           "fixed_batch_size":len(batch)}
    for i,name in enumerate(names):
        gi = torch.autograd.grad(components[i], params, retain_graph=True)
        gv = flat(gi)
        coeff = float((weights[i]/components[i]).detach())
        wv = gv * coeff
        raw.append(gv)
        weighted.append(wv)
        out[f"component_{name}"] = float(components[i].detach())
        out[f"weight_{name}"] = float(weights[i].detach())
        out[f"coefficient_p_over_L_{name}"] = coeff
        out[f"raw_component_grad_norm_{name}"] = float(torch.linalg.norm(gv))
        out[f"weighted_component_grad_norm_{name}"] = float(torch.linalg.norm(wv))
    full_gradient = flat(torch.autograd.grad(full, params, retain_graph=True))
    total = flat(torch.autograd.grad(scaled, params))
    reconstructed = sum(weighted)
    out["total_parameter_grad_norm"] = float(torch.linalg.norm(total))
    wd = 1e-4 * flat(params)
    out["weight_decay_term_norm_at_probe"] = float(torch.linalg.norm(wd))
    out["weight_decay_to_loss_grad_norm_ratio"] = out["weight_decay_term_norm_at_probe"] / max(out["total_parameter_grad_norm"],1e-30)
    out["loss_plus_weight_decay_grad_norm"] = float(torch.linalg.norm(total+wd))
    out["full_kl_parameter_grad_norm"] = float(torch.linalg.norm(full_gradient))
    out["full_vs_scaled_gradient_max_abs_error"] = float((total-full_gradient).abs().max())
    out["full_vs_scaled_gradient_relative_l2_error"] = float(torch.linalg.norm(total-full_gradient) / max(torch.linalg.norm(full_gradient), torch.tensor(1e-30,dtype=torch.float64)))
    out["sum_weighted_component_grad_norms"] = sum(out[f"weighted_component_grad_norm_{n}"] for n in names)
    out["cancellation_ratio_total_over_sum"] = out["total_parameter_grad_norm"] / max(out["sum_weighted_component_grad_norms"], 1e-30)
    out["gradient_identity_max_abs_error"] = float((total-reconstructed).abs().max())
    out["gradient_identity_relative_l2_error"] = float(torch.linalg.norm(total-reconstructed) / max(torch.linalg.norm(total), torch.tensor(1e-30,dtype=torch.float64)))
    for i in range(3):
        for j in range(i+1,3):
            den = float(torch.linalg.norm(weighted[i]) * torch.linalg.norm(weighted[j]))
            out[f"cosine_{names[i]}_{names[j]}"] = float(torch.dot(weighted[i],weighted[j]))/den if den else None
    if not all(torch.equal(p,b) for p,b in zip(params,before)):
        raise RuntimeError("diagnostic changed model parameters")
    if not all(math.isfinite(v) for v in out.values() if isinstance(v,(float,int))):
        raise RuntimeError("nonfinite checkpoint gradient diagnostic")
    return out


def diagnose(groups, base, duplicates):
    # Publication adapter. Only freshly generated local runs are accepted by replay.py.
    global HERE, STAGE_A, STAGE_B, STAGE_C, RESULTS
    STAGE_A = base / 'stage_a'
    STAGE_B = base / 'stage_b'
    STAGE_C = base / 'stage_c'
    RESULTS = STAGE_B / 'results'
    HERE = base / 'stage_c'
    HERE.mkdir()
    stage_b_precheck = precheck = {'duplicate_feature_vectors': duplicates}
    if len(groups) != 6:
        raise ValueError('expected six fold/rate combinations')
    MLP = frozen.original_mlp_class()
    predictions = []
    gradients = []
    initial_gradients = []
    epochs_out = []
    windows = []
    loss_out = []
    checkpoint_files = []
    for fold in (0,1):
        group0 = groups[(fold,0)]
        truth = group0["validation_y"].reshape(-1).astype(np.float64)
        clean_train = np.asarray([float(x) for x in np.load(STAGE_A/f"protocol/pollution/fold{fold}_0pct.npz")["clean_train_labels"]], dtype=np.float64)
        validation = stats(truth)
        zero_mae = float(np.abs(truth).mean())
        mean_mae = float(np.abs(truth-clean_train.mean()).mean())
        median_mae = float(np.abs(truth-np.median(clean_train)).mean())
        frozen.seed_all(11)
        initial = MLP(input_dim=8, hidden_sizes=(16,32,16,8),activation="elu",num_classes=1).cpu()
        if frozen.model_initial_hash(initial) != group0["model_hash"]:
            raise RuntimeError("reconstructed initial parameters differ from frozen init hash")
        initial_prediction = predict(initial, group0["validation_x"])
        initial_stats = stats(initial_prediction)
        initial_mae = float(np.abs(initial_prediction-truth).mean())
        initial_vector = flat(list(initial.parameters()))
        for pct in (0,10,20):
            group = groups[(fold,pct)]
            if not np.array_equal(group["validation_y"].reshape(-1),truth):
                raise RuntimeError("validation labels changed between pollution settings")
            for method in ("GAR","Scale-GAR","H-GAR"):
                initial_gradients.append({"fold":fold,"pollution_percent":pct,"method":method,
                                          "diagnostic_point":"reconstructed_seed11_initial_parameters",
                                          **gradient_probe(initial,group,method)})
                run_id=f"{method.replace('-', '_')}_fold{fold}_{pct}pct"
                run=RESULTS/f"fold{fold}"/run_id
                summary=json.loads((run/"summary.json").read_text(encoding="utf-8"))
                ckpt_path=run/"best_checkpoint.pt"
                checkpoint_files.append(str(ckpt_path.relative_to(base)).replace("\\","/"))
                ckpt=load_checkpoint(ckpt_path)
                model=MLP(input_dim=8,hidden_sizes=(16,32,16,8),activation="elu",num_classes=1).cpu()
                model.load_state_dict(ckpt["model_state_dict"],strict=True)
                pred=predict(model,group["validation_x"])
                mae=float(np.abs(pred-truth).mean())
                if not math.isclose(mae,summary["best_validation_mae"],rel_tol=0,abs_tol=2e-6):
                    raise RuntimeError("checkpoint MAE differs from Stage B summary")
                ps=stats(pred)
                param_delta=float(torch.linalg.norm(flat(list(model.parameters()))-initial_vector))
                predictions.append({"fold":fold,"pollution_percent":pct,"method":method,"run_id":run_id,
                    **{f"validation_label_{k}":v for k,v in validation.items()},
                    "validation_count":len(truth),"clean_train_label_mean":float(clean_train.mean()),
                    "clean_train_label_median":float(np.median(clean_train)),
                    "zero_predictor_mae":zero_mae,"train_mean_predictor_mae":mean_mae,
                    "train_median_predictor_mae":median_mae,
                    **{f"reconstructed_initial_prediction_{k}":v for k,v in initial_stats.items()},
                    "reconstructed_initial_mae":initial_mae,
                    **{f"best_prediction_{k}":v for k,v in ps.items()},
                    "best_checkpoint_mae":mae,
                    "mae_below_zero_predictor":zero_mae-mae,
                    "mae_below_train_mean_predictor":mean_mae-mae,
                    "mae_below_train_median_predictor":median_mae-mae,
                    "best_epoch":summary["best_epoch"],
                    "checkpoint_parameter_change_from_initial_norm":param_delta,
                    "checkpoint_sha256":sha(ckpt_path)})
                g=gradient_probe(model,group,method)
                gradients.append({"fold":fold,"pollution_percent":pct,"method":method,"run_id":run_id,
                                  "checkpoint_epoch":summary["best_epoch"],**g})
                e=pd.read_csv(run/"epoch_metrics.csv")
                s=pd.read_csv(run/"step_trace.csv")
                assert len(e)==100 and len(s)==200
                for ep in (1,10,50,75,100):
                    r=e.loc[e.epoch==ep].iloc[0]
                    epochs_out.append({"fold":fold,"pollution_percent":pct,"method":method,
                        "epoch":ep,"train_mae":float(r.train_mae),"validation_mae":float(r.validation_mae),
                        "train_batch_full_kl_loss":float(r.train_batch_full_kl_loss),
                        "train_batch_scaled_loss":float(r.train_batch_scaled_loss),
                        "training_lr":float(r.training_lr)})
                w={"fold":fold,"pollution_percent":pct,"method":method,
                   "best_epoch":summary["best_epoch"],
                   "train_mae_change_epoch1_to_10":float(e.train_mae.iloc[9]-e.train_mae.iloc[0]),
                   "validation_mae_change_epoch1_to_10":float(e.validation_mae.iloc[9]-e.validation_mae.iloc[0]),
                   "train_mae_change_epoch1_to_100":float(e.train_mae.iloc[99]-e.train_mae.iloc[0]),
                   "validation_mae_change_epoch1_to_100":float(e.validation_mae.iloc[99]-e.validation_mae.iloc[0]),
                   "train_mae_decrease_epoch_fraction":float(np.mean(np.diff(e.train_mae)<0)),
                   "validation_mae_decrease_epoch_fraction":float(np.mean(np.diff(e.validation_mae)<0))}
                for boundary in (50,75):
                    # Positive improvement = prior MAE minus later MAE, 5 epochs before/after.
                    pre=e.loc[e.epoch==boundary-5].iloc[0]
                    at=e.loc[e.epoch==boundary].iloc[0]
                    post=e.loc[e.epoch==boundary+5].iloc[0]
                    for metric in ("train_mae","validation_mae"):
                        w[f"{metric}_improvement_before_epoch{boundary}"]=float(pre[metric]-at[metric])
                        w[f"{metric}_improvement_after_epoch{boundary}"]=float(at[metric]-post[metric])
                windows.append(w)
                l={"fold":fold,"pollution_percent":pct,"method":method,
                   "full_kl_loss_first":float(s.full_kl_loss.iloc[0]),
                   "full_kl_loss_last":float(s.full_kl_loss.iloc[-1]),
                   "scaled_loss_first":float(s.scaled_loss.iloc[0]),
                   "scaled_loss_last":float(s.scaled_loss.iloc[-1]),
                   "rdiff_weight_over_0p99_fraction":float(np.mean(s.kl_weight_rdiff>0.99)),
                   "rdiff_weight_over_0p999_fraction":float(np.mean(s.kl_weight_rdiff>0.999))}
                for part in ("pearson","mae","rdiff"):
                    for prefix in ("component","kl_weight","p_over_L"):
                        field=f"{prefix}_{part}"
                        l[f"{field}_first"]=float(s[field].iloc[0])
                        l[f"{field}_median"]=float(s[field].median())
                        l[f"{field}_last"]=float(s[field].iloc[-1])
                loss_out.append(l)
    for name,rows in (("prediction_diagnostics.csv",predictions),("checkpoint_gradient_diagnostics.csv",gradients),
                      ("reconstructed_initial_gradient_diagnostics.csv",initial_gradients),
                      ("selected_epoch_metrics.csv",epochs_out),("learning_curve_windows.csv",windows),
                      ("loss_trace_diagnostics.csv",loss_out)):
        pd.DataFrame(rows).to_csv(HERE/name,index=False,float_format="%.12g")
    results={"experiment_id":"EXP-005-Stage-C","status":"read_only_diagnostic_no_training",
        "checkpoint_count":len(checkpoint_files),"checkpoint_paths":checkpoint_files,
        "initial_model_reconstruction":"seed 11, original MLP source, exact initial parameter hash match; not an archived epoch-0 checkpoint",
        "other_epoch_checkpoints_available":False,
        "historical_step_gradient_norms_available":False,
        "historical_step_parameter_norms_available":False,
        "historical_optimizer_momentum_buffers_available":False,
        "gradient_diagnostic":"autograd at each archived best checkpoint and fixed first train batch; no optimizer created or step called",
        "test_labels_parsed":False,"test_predictions_computed":False,
        "rows":{"prediction":len(predictions),"checkpoint_gradient":len(gradients),
                "reconstructed_initial_gradient":len(initial_gradients),"selected_epoch":len(epochs_out),
                "learning_curve_windows":len(windows),"loss_trace":len(loss_out)},
        "core_diagnostic_counts":{
            "polluted_checkpoints":sum(x["pollution_percent"]>0 for x in predictions),
            "polluted_checkpoints_worse_than_zero_predictor":sum(x["pollution_percent"]>0 and x["best_checkpoint_mae"]>x["zero_predictor_mae"] for x in predictions),
            "polluted_checkpoints_worse_than_train_mean_predictor":sum(x["pollution_percent"]>0 and x["best_checkpoint_mae"]>x["train_mean_predictor_mae"] for x in predictions),
            "polluted_trajectories_rdiff_weight_above_0p999_all_steps":sum(x["pollution_percent"]>0 and x["rdiff_weight_over_0p999_fraction"]==1.0 for x in loss_out),
            "checkpoint_gradient_max_full_vs_scaled_relative_l2_error":max(x["full_vs_scaled_gradient_relative_l2_error"] for x in gradients),
            "checkpoint_gradient_min_polluted_cancellation_ratio":min(x["cancellation_ratio_total_over_sum"] for x in gradients if x["pollution_percent"]>0)
        },
        "output_files":["prediction_diagnostics.csv","checkpoint_gradient_diagnostics.csv",
                        "reconstructed_initial_gradient_diagnostics.csv","selected_epoch_metrics.csv",
                        "learning_curve_windows.csv","loss_trace_diagnostics.csv"],
        "stage_b_precheck_duplicate_vectors":stage_b_precheck["duplicate_feature_vectors"],
        "environment":{"python":sys.version,"torch":torch.__version__,"numpy":np.__version__,
                       "platform":platform.platform()},
        "code_sha256":sha(Path(__file__)),
        "run_command":" ".join([sys.executable]+sys.argv)}
    (HERE/"DIAGNOSTIC_RESULTS.json").write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("diagnosed",len(predictions),"checkpoints; gradient identity max error",max(x["gradient_identity_max_abs_error"] for x in gradients))
