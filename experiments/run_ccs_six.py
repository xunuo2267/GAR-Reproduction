"""D-007 only. Pass --resume for a safely committed, non-incident interruption."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ccs_batch as b


def config_frozen():
    config = b.load_json(b.ROOT / 'configs/ccs_six.json')
    old = b.ROOT / config['reference_run']
    from src.release_pins import pinned
    pinned(old / 'GRID_REPORT.json')
    report = b.load_json(old / 'GRID_REPORT.json')
    if (report['planned'] != 675 or report['unrun'] or report['interrupted'] or report['test_evaluated']
            or b.sha(old / 'selection_manifest_audited.json') != report['selection_source_sha256']):
        raise ValueError('Unexpected D-006 selection manifest')
    if (b.load_json(old / 'RUN_AUDIT.json')['checks_passed'] is not True or
            b.load_json(old / 'RUN_AUDIT.json')['test_arrays_accessed'] is not False):
        raise ValueError('D-006 reference audit unavailable')
    previous = b.load_json(old / 'config.json')
    for key in ['learning_rates','weight_decays','seed','folds','epochs','batch_size','momentum',
                'milestones','gamma','cpu_threads','interop_threads','workers','startup_available_gib',
                'stop_available_gib','error_metric_policy','candidate_failure_policy','constant_correlation_policy',
                'test_rng_policy','tie_rule','preprocessing','comparison_level']:
        if config[key] != previous[key]:
            raise ValueError('Non-equivalent reference configuration: ' + key)
    if (tuple(config['methods']) != b.SIX or len(b.tasks(config)) != 1350 or
            [config['parameters'][m] for m in b.SIX] != [[.25,1,4]]*3 + [[.5,1,2],[1,2,4],[.2,1,4]] or
            config['max_training_seconds'] != 28800 or config['max_artifact_bytes'] != 4*b.GIB):
        raise ValueError('D-007 plan or budget mismatch')
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--replay-rank-states', type=Path,
                        help='Only for reproducing a prior batch using its archived Python states')
    args = parser.parse_args()
    run = Path(args.run_dir).resolve()
    if run.parent != (b.ROOT/'results/A/A2b_CCS/paper5').resolve():
        raise ValueError('Use a fresh run under results/A/A2b_CCS/paper5')
    cfg = config_frozen()
    if args.replay_rank_states is not None:
        if args.resume:
            raise ValueError('Resume uses the original stored states automatically')
        cfg['replay_rank_states'] = str(args.replay_rank_states.resolve())
    b.run_batch(run, cfg, resume=args.resume)


if __name__ == '__main__':
    main()
