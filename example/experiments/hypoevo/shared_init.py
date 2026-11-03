"""Shared initial populations for the call-budget TSP run (PLAN_niching.md §4.9).

For each seed, the valid i1 programs EoH generated while initializing that seed's pilot run
(outputs/tsp_eohs_pilot, 300k tokens). EoH and PartEvo both start from them, so the LLM-call budget
is spent on evolution only. Scores are distinct, so neither method's score-based dedup drops a seed.
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pilot', type=Path, default=HERE / 'outputs/tsp_eohs_pilot/tsp_eohs/eoh')
    parser.add_argument('--seeds', nargs='+', type=int, default=[2024, 2025, 2026])
    parser.add_argument('--size', type=int, default=16)
    args = parser.parse_args()
    for seed in args.seeds:
        rows = [json.loads(l) for l in (args.pilot / str(seed) / 'candidates.jsonl').open()]
        init = [r for r in rows if r['operator'] == 'i1' and r['score'] is not None][:args.size]
        assert len(init) == args.size and len({r['score'] for r in init}) == args.size
        out = HERE / f'seeds/tsp_eohs_init_{seed}.json'
        out.write_text(json.dumps([{'algorithm': r['concept'], 'code': r['code'], 'pilot_sample_num': r['sample_num'],
                                    'pilot_search_score': r['score']} for r in init], indent=1))
        print(f'{out.name}: {len(init)} programs, best search gap {-max(r["score"] for r in init):.4f}')


if __name__ == '__main__':
    main()
