"""EXP-005 Stage D: no optimizer; frozen checkpoint shift/gradient diagnostics."""
from __future__ import annotations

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

HERE=Path(__file__).resolve().parent
STAGE_B=HERE.parent/"ccs_stage_b"
STAGE_C=HERE.parent/"ccs_stage_c"
STAGE_A=HERE.parent/"ccs_stage_a"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def checkpoint_model(fold,pct,method,group):
    run_id=f"{method.replace('-', '_')}_fold{fold}_{pct}pct"
    run=STAGE_B/"results"/f"fold{fold}"/run_id
    summary=json.loads((run/"summary.json").read_text(encoding="utf-8"))
    checkpoint=torch.load(str(run/"best_checkpoint.pt"),map_location="cpu")
    model=frozen.original_mlp_class()(input_dim=8,hidden_sizes=(16,32,16,8),activation="elu",num_classes=1).cpu()
    model.load_state_dict(checkpoint["model_state_dict"],strict=True)
    model.eval()
    if not hasattr(model,"fc") or model.fc.bias is None:
        raise RuntimeError("expected additive output bias missing")
    return model,summary,run,sha(run/"best_checkpoint.pt")


def predict(model,x):
    with torch.no_grad():
        output,_=model(torch.from_numpy(x))
    return output.numpy().reshape(-1).astype(np.float64)


def distribution(x):
    x=np.asarray(x,dtype=np.float64)
    return {"mean":float(x.mean()),"population_std":float(x.std(ddof=0)),
            "min":float(x.min()),"max":float(x.max())}


def flatten(gradients):
    return torch.cat([g.detach().double().reshape(-1) for g in gradients])


def components_for_method(prediction,target,method,delta,gamma):
    if method=="Scale-GAR":
        return scale_components(prediction,target,gamma)
    return gar_components(prediction,target,method,delta)[0]


def output_shift_probe(prediction,target,method,delta,gamma,shift):
    """Differentiable output shift; double precision and no model update."""
    base_prediction=prediction.detach().double()
    y=target.detach().double()
    c=torch.tensor(float(shift),dtype=torch.float64,requires_grad=True)
    comp=components_for_method(base_prediction+c,y,method,delta,gamma)
    comp_base=components_for_method(base_prediction,y,method,delta,gamma)
    scaled,full=gar_objectives(comp,0.2)
    weights=kl_weights(comp,0.2)
    names=("pearson","mae","rdiff")
    result={"shift_value":float(c.detach()),"method":method,
            "full_kl_loss":float(full.detach()),"scaled_training_loss":float(scaled.detach())}
    for i,name in enumerate(names):
        result[f"component_{name}"]=float(comp[i].detach())
        result[f"component_{name}_change_vs_c0"]=float((comp[i]-comp_base[i]).detach())
        result[f"weight_{name}"]=float(weights[i].detach())
        result[f"coefficient_p_over_L_{name}"]=float((weights[i]/comp[i]).detach())
        result[f"autograd_d_component_{name}_dc"]=float(torch.autograd.grad(comp[i],c,retain_graph=True)[0].detach())
    actual_full=float(torch.autograd.grad(full,c,retain_graph=True)[0].detach())
    actual_scaled=float(torch.autograd.grad(scaled,c)[0].detach())
    # PyTorch L1Loss uses zero subgradient at exact zero residual.
    sign_mean=float(torch.sign(base_prediction+c.detach()-y).mean())
    theoretical=result["coefficient_p_over_L_mae"]*sign_mean
    result.update({"mean_pytorch_sign_residual":sign_mean,
                   "theoretical_d_aggregate_dc":theoretical,
                   "autograd_d_full_kl_dc":actual_full,
                   "autograd_d_scaled_training_dc":actual_scaled,
                   "full_gradient_abs_error":abs(actual_full-theoretical),
                   "scaled_gradient_abs_error":abs(actual_scaled-theoretical),
                   "full_vs_scaled_gradient_abs_error":abs(actual_full-actual_scaled)})
    if any(abs(result[f"autograd_d_component_{name}_dc"])>1e-9 for name in ("pearson","rdiff")):
        raise RuntimeError("expected shift invariance failed for "+method)
    if result["full_gradient_abs_error"]>1e-9 or result["scaled_gradient_abs_error"]>1e-9:
        raise RuntimeError("aggregate shift derivative identity failed for "+method)
    return result


def own_bias_gradient(model,x,y,method,delta,gamma):
    pred,_=model(x)
    loss=frozen.method_criterion(method,delta,gamma)(pred,y)
    bias=model.fc.bias
    grad=torch.autograd.grad(loss,bias)[0]
    return float(grad.detach().reshape(-1)[0])


def common_model_probe(model,x,y,method,delta,gamma):
    """One model/one batch, alternate loss only; no update or grad accumulation."""
    model.train()
    params=list(model.parameters())
    before=[p.detach().clone() for p in params]
    prediction,_=model(x)
    comp=components_for_method(prediction,y,method,delta,gamma)
    scaled,full=gar_objectives(comp,0.2)
    weights=kl_weights(comp,0.2)
    names=("pearson","mae","rdiff")
    output={"method":method,"parameter_norm":float(torch.linalg.norm(flatten(params))),
            "output_bias_parameter_name":"fc.bias",
            "output_bias_value":float(model.fc.bias.detach().reshape(-1)[0]),
            "full_kl_loss":float(full.detach()),"scaled_training_loss":float(scaled.detach())}
    contributions=[]
    for i,name in enumerate(names):
        gs=torch.autograd.grad(comp[i],params,retain_graph=True)
        raw=flatten(gs)
        coefficient=float((weights[i]/comp[i]).detach())
        weighted=raw*coefficient
        contributions.append(weighted)
        output[f"component_{name}"]=float(comp[i].detach())
        output[f"weight_{name}"]=float(weights[i].detach())
        output[f"coefficient_p_over_L_{name}"]=coefficient
        output[f"raw_gradient_norm_{name}"]=float(torch.linalg.norm(raw))
        output[f"weighted_gradient_norm_{name}"]=float(torch.linalg.norm(weighted))
        output[f"raw_output_bias_gradient_{name}"]=float(gs[-1].detach().reshape(-1)[0])
        output[f"weighted_output_bias_gradient_{name}"]=float(gs[-1].detach().reshape(-1)[0])*coefficient
    full_grad=flatten(torch.autograd.grad(full,params,retain_graph=True))
    total=flatten(torch.autograd.grad(scaled,params))
    reconstructed=sum(contributions)
    output["total_gradient_norm"]=float(torch.linalg.norm(total))
    output["sum_contribution_norms"]=sum(output[f"weighted_gradient_norm_{n}"] for n in names)
    output["cancellation_ratio_total_over_sum"]=output["total_gradient_norm"]/max(output["sum_contribution_norms"],1e-30)
    output["full_scaled_gradient_relative_l2_error"]=float(torch.linalg.norm(full_grad-total))/max(float(torch.linalg.norm(full_grad)),1e-30)
    output["coefficient_gradient_identity_relative_l2_error"]=float(torch.linalg.norm(reconstructed-total))/max(output["total_gradient_norm"],1e-30)
    output["total_output_bias_gradient"]=float(total[-1])
    output["sum_contribution_output_bias_gradient"]=sum(output[f"weighted_output_bias_gradient_{n}"] for n in names)
    for i in range(3):
        for j in range(i+1,3):
            n1=float(torch.linalg.norm(contributions[i])); n2=float(torch.linalg.norm(contributions[j]))
            output[f"weighted_gradient_cosine_{names[i]}_{names[j]}"]=float(torch.dot(contributions[i],contributions[j]))/(n1*n2) if n1*n2 else None
    if any(not torch.equal(a,b) for a,b in zip(before,params)):
        raise RuntimeError("common model parameters changed")
    if output["full_scaled_gradient_relative_l2_error"]>1e-4 or output["coefficient_gradient_identity_relative_l2_error"]>1e-4:
        raise RuntimeError("common model gradient identity failed")
    return output


def diagnose(groups, base, duplicates):
    # Publication adapter. Only freshly generated local runs are accepted by replay.py.
    global HERE, STAGE_A, STAGE_B, STAGE_C, RESULTS
    STAGE_A = base / 'stage_a'
    STAGE_B = base / 'stage_b'
    STAGE_C = base / 'stage_c'
    RESULTS = STAGE_B / 'results'
    HERE = base / 'stage_d'
    HERE.mkdir()
    stage_b_precheck = precheck = {'duplicate_feature_vectors': duplicates}
    if len(groups) != 6:
        raise ValueError('expected six fold/rate combinations')
    stage_c_prediction=pd.read_csv(STAGE_C/"prediction_diagnostics.csv")
    shift_rows=[]; shift_grad_rows=[]; common_rows=[]
    for fold in (0,1):
        for pct in (10,20):
            group=groups[(fold,pct)]
            batch=fixed_training_batches(len(group["train_indices"]),seed=11)[0]
            x=torch.from_numpy(group["train_x"][batch]); y=torch.from_numpy(group["train_y"][batch])
            delta=float(group["gamma_row"]["huber_delta"])
            gamma=float(group["gamma_row"]["gamma_preflight"])
            clean_group=groups[(fold,0)]
            gar_model,_,_,gar_hash=checkpoint_model(fold,pct,"GAR",group)
            for method in ("GAR","Scale-GAR","H-GAR"):
                model,summary,run,checkpoint_hash=checkpoint_model(fold,pct,method,group)
                clean_model,clean_summary,_,_=checkpoint_model(fold,0,method,clean_group)
                train_pred=predict(model,group["train_x"])
                observed=group["train_y"].reshape(-1).astype(np.float64)
                shift=float(np.median(observed-train_pred))
                val_pred=predict(model,group["validation_x"])
                val_truth=group["validation_y"].reshape(-1).astype(np.float64)
                corrected=val_pred+shift
                before_mae=float(np.abs(val_pred-val_truth).mean())
                after_mae=float(np.abs(corrected-val_truth).mean())
                before_rmse=float(np.sqrt(np.square(val_pred-val_truth).mean()))
                after_rmse=float(np.sqrt(np.square(corrected-val_truth).mean()))
                if not math.isclose(before_mae,summary["best_validation_mae"],rel_tol=0,abs_tol=2e-6):
                    raise RuntimeError("best checkpoint mismatch Stage B summary")
                train_resid=observed-train_pred
                if not math.isclose(shift,float(np.median(train_resid)),rel_tol=0,abs_tol=0):
                    raise RuntimeError("shift uses non-training data")
                row={"fold":fold,"pollution_percent":pct,"method":method,
                     "best_epoch":summary["best_epoch"],"checkpoint_sha256":checkpoint_hash,
                     "train_count":len(observed),"validation_count":len(val_truth),
                     "train_observed_label_mean":float(observed.mean()),
                     "train_observed_label_median":float(np.median(observed)),
                     "train_prediction_mean":float(train_pred.mean()),
                     "train_prediction_population_std":float(train_pred.std(ddof=0)),
                     "train_residual_median_shift":shift,
                     "train_residual_mean":float(train_resid.mean()),
                     "pollution_selected_count":int(len(np.load(STAGE_A/group["gamma_row"]["artifact"])["selected_train_positions"])),
                     "mae_before":before_mae,"mae_after":after_mae,
                     "mae_improvement":before_mae-after_mae,
                     "rmse_before":before_rmse,"rmse_after":after_rmse,
                     "rmse_improvement":before_rmse-after_rmse,
                     "clean_training_checkpoint_mae_same_fold_method":clean_summary["best_validation_mae"],
                     "remaining_mae_gap_to_clean_training_checkpoint":after_mae-clean_summary["best_validation_mae"],
                     **{f"prediction_before_{k}":v for k,v in distribution(val_pred).items()},
                     **{f"prediction_after_{k}":v for k,v in distribution(corrected).items()},
                     "validation_label_mean":float(val_truth.mean()),
                     "validation_label_population_std":float(val_truth.std(ddof=0)),
                     "correction_fitted_on":"current observed train labels and train predictions only",
                     "validation_labels_used_to_choose_shift":False,"test_labels_used":False}
                previous=stage_c_prediction[(stage_c_prediction.fold==fold)&
                                            (stage_c_prediction.pollution_percent==pct)&
                                            (stage_c_prediction.method==method)]
                if len(previous)!=1:
                    raise RuntimeError("Stage C initial-model diagnostic missing")
                prior=previous.iloc[0]
                row["reconstructed_initial_prediction_mean_from_stage_c"]=float(prior.reconstructed_initial_prediction_mean)
                row["reconstructed_initial_prediction_population_std_from_stage_c"]=float(prior.reconstructed_initial_prediction_population_std)
                row["reconstructed_initial_mae_from_stage_c"]=float(prior.reconstructed_initial_mae)
                row["best_minus_reconstructed_initial_prediction_mean"]=row["prediction_before_mean"]-row["reconstructed_initial_prediction_mean_from_stage_c"]
                if not math.isclose(row["prediction_before_population_std"],row["prediction_after_population_std"],rel_tol=0,abs_tol=1e-12):
                    raise RuntimeError("constant shift changed prediction variance")
                shift_rows.append(row)
                pred_batch,_=model(x)
                own_bias=own_bias_gradient(model,x,y,method,delta,gamma)
                for point,offset in (("zero",0.0),("train_median_residual",shift)):
                    probe=output_shift_probe(pred_batch,y,method,delta,gamma,offset)
                    probe.update({"fold":fold,"pollution_percent":pct,"checkpoint_method":method,
                                  "point":point,"checkpoint_sha256":checkpoint_hash,
                                  "final_output_bias_present":True,
                                  "own_checkpoint_output_bias_training_gradient_at_c0":own_bias if point=="zero" else None})
                    if point=="zero":
                        probe["bias_vs_shift_gradient_abs_error"]=abs(own_bias-probe["autograd_d_scaled_training_dc"])
                    else:
                        probe["bias_vs_shift_gradient_abs_error"]=None
                    shift_grad_rows.append(probe)
                # Shared GAR checkpoint parameters: apply each method's loss to exactly the same predictions/batch.
                comp=common_model_probe(gar_model,x,y,method,delta,gamma)
                comp.update({"fold":fold,"pollution_percent":pct,
                             "shared_model_checkpoint_method":"GAR",
                             "shared_model_checkpoint_sha256":gar_hash,
                             "fixed_batch_train_raw_indices_sha256":group["gamma_row"]["fixed_batch_raw_indices_sha256"]})
                common_rows.append(comp)
    for name,rows in (("posthoc_shift_results.csv",shift_rows),
                      ("shift_invariance_gradients.csv",shift_grad_rows),
                      ("common_model_gradient_contributions.csv",common_rows)):
        pd.DataFrame(rows).to_csv(HERE/name,index=False,float_format="%.12g")
    results={"experiment_id":"EXP-005-Stage-D","status":"completed_read_only_no_training",
        "checkpoint_count":len(shift_rows),"shift_autograd_points":len(shift_grad_rows),
        "common_model_method_probes":len(common_rows),
        "no_optimizer_created":True,"optimizer_steps":0,
        "stage_b_results_modified":False,"stage_c_results_modified":False,
        "test_labels_read":False,"test_predictions_computed":False,
        "posthoc_shift_is_official_stage_b_result":False,
        "posthoc_shift_summary":{
            "all_12_mae_improved":all(x["mae_improvement"]>0 for x in shift_rows),
            "mae_improvement_min":min(x["mae_improvement"] for x in shift_rows),
            "mae_improvement_max":max(x["mae_improvement"] for x in shift_rows),
            "corrected_mae_min":min(x["mae_after"] for x in shift_rows),
            "corrected_mae_max":max(x["mae_after"] for x in shift_rows),
            "remaining_gap_to_clean_checkpoint_min":min(x["remaining_mae_gap_to_clean_training_checkpoint"] for x in shift_rows),
            "remaining_gap_to_clean_checkpoint_max":max(x["remaining_mae_gap_to_clean_training_checkpoint"] for x in shift_rows),
            "max_prediction_sd_change":max(abs(x["prediction_after_population_std"]-x["prediction_before_population_std"]) for x in shift_rows)},
        "max_pearson_shift_gradient_abs":max(abs(x["autograd_d_component_pearson_dc"]) for x in shift_grad_rows),
        "max_rdiff_shift_gradient_abs":max(abs(x["autograd_d_component_rdiff_dc"]) for x in shift_grad_rows),
        "max_full_theory_gradient_abs_error":max(x["full_gradient_abs_error"] for x in shift_grad_rows),
        "max_scaled_theory_gradient_abs_error":max(x["scaled_gradient_abs_error"] for x in shift_grad_rows),
        "max_bias_shift_gradient_abs_error_at_c0":max(x["bias_vs_shift_gradient_abs_error"] for x in shift_grad_rows if x["point"]=="zero"),
        "upstream_duplicate_feature_audit":precheck["duplicate_feature_vectors"],
        "environment":{"python":sys.version,"torch":torch.__version__,"numpy":np.__version__,"platform":platform.platform()},
        "code_sha256":sha(__file__),"command":" ".join([sys.executable]+sys.argv),
        "output_files":["posthoc_shift_results.csv","shift_invariance_gradients.csv","common_model_gradient_contributions.csv"]}
    (HERE/"DIAGNOSTIC_RESULTS.json").write_text(json.dumps(results,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    print("diagnosed",len(shift_rows),"checkpoints; max invariance grads",
          results["max_pearson_shift_gradient_abs"],results["max_rdiff_shift_gradient_abs"])
