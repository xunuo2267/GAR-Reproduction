"""D-009 only. Run once after self-checks. No original data or test loader."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import ccs_batch as b, pt_batch as pt


def config_frozen():
    if b.sha(pt.CONFIG) != 'fa66768bcfef78bbbd3b781b3f11d0264e2b9edc5a9989ebd53f10b14661247e':
        raise ValueError('D-009 configuration changed')
    from src.release_pins import export_pin
    return dict(b.load_json(pt.CONFIG), development_sha256=export_pin("PT"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true', help='Verified clean interruption only')
    args = parser.parse_args()
    rng = b.load_json(pt.BASE / 'rng_selfcheck.json')
    if rng['status'] != 'passed' or any(b.sha(b.ROOT / k) != v for k, v in rng['sha256'].items()):
        raise ValueError('Missing or stale RNG checks')
    b.run_batch(pt.RUN, config_frozen(), resume=args.resume)


if __name__ == '__main__':
    main()
