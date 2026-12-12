"""Initial algorithms for a FrontierOR task (docs/frontieror/README.md, T5).

The challenge allows no hand-written algorithm, and the template only returns {} (score 0), so every method's initial
population comes from the model. This follows the starter agent's loop: ask for a complete `solve`, run it on the
search instances, and while an instance fails, send each instance's result back and ask for a fix. A slot keeps its
best attempt if it solves at least one instance; later slots are asked for an algorithm unlike the ones already kept.

The file written is a seed population for run_experiment.py (config["task_specs"][task]["seed_population"]), shared by
every method, with the cost of making it in <output-dir>/<task>/<seed>/meta.json; attempts.jsonl and llm_trace.jsonl
there keep every reply and result. Each program is stored as the methods will evaluate it: rebuilt on the template the
way EoH and PartEvo rebuild a reply (SampleTrimmer), and scored in that form.

    python frontieror_seeds.py --config config_frontieror.json --task fischetti1998 --seeds 2024 --run
    python frontieror_seeds.py --config config_frontieror.json --task fischetti1998 --smoke   # fake LLM, no credentials
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
os.environ['LLM4AD_MINIMAL_IMPORTS'] = '1'

import numpy as np

from llm4ad.base import SampleTrimmer
from llm4ad.method.hypoevo.runtime import BudgetExhausted, BudgetedLLM
from frontieror_task import FrontierORTask

SYSTEM = 'You design optimization algorithms and implement them as correct, efficient Python.'
INIT = '''{task}

Interface:
```python
{template}
```
{avoid}
Design an algorithm for this problem. Describe it in one or two sentences inside <concept></concept>, then give the \
complete implementation of `solve` in one ```python block.'''
# --exact: a model whose solutions to small instances serve as references and counterexamples (frontieror_prepare.py).
EXACT = '''{task}

Interface:
```python
{template}
```
{avoid}
Write an exact method for small instances of this problem: a complete mixed-integer or constraint-programming model with \
every constraint of the statement and nothing stricter than the statement, solved with ortools or highspy to proven \
optimality. All quantities the statement leaves free (such as start times) must be decision variables. Return the best \
solution found when time runs out. Describe the model in one or two sentences inside <concept></concept>, then give the \
complete implementation of `solve` in one ```python block.'''
AVOID = '''
Algorithms already written for this problem; design one that differs in its core approach:
{concepts}
'''
REPAIR = '''Your code was run on the test instances:

{report}

Fix what went wrong and return the complete corrected `solve`, keeping the algorithm unless it causes the failure. \
Describe it inside <concept></concept> and give one ```python block.'''
NOT_EXACT = '''Your code was run on the test instances:

{report}

A better feasible solution is known to exist (score 1), so this is not an exact method: either the model excludes \
solutions the statement allows, or the solver stopped early. Find which constraint is stricter than the statement, or \
speed the model up, and return the complete corrected `solve`. Describe it inside <concept></concept> and give one \
```python block.'''
GATE = ('The code was rejected before it ran: {error}. Every import and every helper function or class must be inside '
        'the body of solve, nothing else at top level, the signature must stay solve(instance: dict, time_limit_s: '
        'int) -> dict, and only these modules may be imported: {modules}.')
NO_CODE = 'Your reply had no ```python block with def solve. Return the complete solve in one ```python block.'


def code_block(reply):
    """The reply's ```python block that defines solve (the longest, if several do)."""
    blocks = [b for b in re.findall(r'```(?:python)?[ \t]*\n(.*?)```', reply, flags=re.S) if 'def solve' in b]
    return max(blocks, key=len) if blocks else None


def concept_of(reply):
    match = re.search(r'<concept>(.*?)</concept>', reply, flags=re.S)
    return ' '.join(match.group(1).split())[:500] if match else 'No description given'


def as_methods_see_it(code, template):
    """The program EoH and PartEvo would build from this code (first def's body on the template, imports hoisted
    into the body); run_experiment.py rebuilds seeds the same way."""
    body = SampleTrimmer.trim_preface_of_function(code)
    program = SampleTrimmer.sample_to_program(body, template)
    return None if program is None else str(program)


def report(result):
    lines = []
    for name, run in result['instances'].items():
        head = f"- {name} (time limit {run['time_limit_s']} s, took {run['wall_s']:.1f} s"
        head += f", peak memory {run['peak_mb']:.0f} MB): "
        if run['status'] == 'ok':
            lines.append(head + f"feasible, objective {run['objective']:g}, score {run['score']:.4f} "
                                f"(1 = the reference solution, higher is better)")
        else:
            lines.append(head + f"{run['status']}: {run['message'][-800:]}")
    return '\n'.join(lines)


def better(a, b):
    """Whether attempt result a beats b: score, then instances solved."""
    return b is None or (a['score'], a.get('feasible_instances', 0)) > (b['score'], b.get('feasible_instances', 0))


def make_seeds(task, llm, size, repairs, log_path, rng=None, ask_for=INIT, target=0.0):
    """Up to `size` seeds, each from one first attempt and up to `repairs` fixes, until the LLM budget runs out. An attempt
    that solves every instance is done once its score reaches target (exact models: the reference's, 1)."""
    seeds, log = [], log_path.open('a', encoding='utf-8')
    try:
        for slot in range(size):
            avoid = AVOID.format(concepts='\n'.join(f'- {s["algorithm"]}' for s in seeds)) if seeds else ''
            ask = [{'role': 'system', 'content': SYSTEM},
                   {'role': 'user', 'content': ask_for.format(task=task.task_description,
                                                              template=task.template_program.strip(), avoid=avoid)}]
            best, messages = None, ask
            for attempt in range(1 + repairs):
                try:
                    reply = llm.draw_sample(messages=messages)
                except BudgetExhausted:
                    return seeds
                raw = code_block(reply)
                code, result = None, None
                if raw is None:
                    feedback = NO_CODE
                else:
                    try:
                        # The gate on the reply as written: rebuilt, a helper above solve would become its body.
                        task.validate(raw)
                    except (ValueError, SyntaxError, TypeError) as exc:
                        result = {'score': None, 'error': f'{type(exc).__name__}: {exc}'}
                    else:
                        code = as_methods_see_it(raw, task.template_program) or raw
                        result = task.evaluate_program(code)
                    if result['score'] is None:
                        feedback = GATE.format(error=result['error'], modules=', '.join(task.allowed_modules))
                    else:
                        solved = result['feasible_instances'] == len(result['instances'])
                        feedback = (NOT_EXACT if solved else REPAIR).format(report=report(result))
                record = {'slot': slot, 'attempt': attempt, 'calls': llm.calls, 'concept': concept_of(reply),
                          'code': code, 'result': result, 'reply': reply}
                log.write(json.dumps(record, ensure_ascii=False) + '\n')
                log.flush()
                if result is not None and result['score'] is not None and better(result, best and best['result']):
                    best = {'algorithm': record['concept'], 'code': code, 'result': result,
                            'attempts': attempt + 1}
                if result is not None and result['score'] is not None and \
                        result['feasible_instances'] == len(result['instances']) and result['score'] >= target:
                    break
                # The next request holds the task, the last reply and what went wrong with it, as the starter's.
                messages = [*ask, {'role': 'assistant', 'content': reply}, {'role': 'user', 'content': feedback}]
            if best is not None and best['result']['score'] > 0:
                seeds.append(best)
        return seeds
    finally:
        log.close()


def main():
    from run_experiment import FakeLLM, load_env

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=HERE / 'config_frontieror.json')
    parser.add_argument('--task', required=True, help='a key of config["task_specs"] with "kind": "frontieror"')
    parser.add_argument('--seeds', nargs='+', type=int, default=[2024], help='one seed file per run seed')
    parser.add_argument('--size', type=int, default=4, help='seeds wanted per file')
    parser.add_argument('--repairs', type=int, default=3, help='fix requests after a slot\'s first attempt')
    parser.add_argument('--max-calls', type=int, default=16, help='LLM calls per seed file')
    parser.add_argument('--output-dir', type=Path, default=HERE / 'outputs/frontieror_seeds')
    parser.add_argument('--out', default='seeds/frontieror_{task}_{seed}.json', help='relative to this directory')
    parser.add_argument('--dotenv', type=Path, default=HERE.parents[2] / '.env')
    parser.add_argument('--force', action='store_true', help='replace an existing seed file')
    parser.add_argument('--exact', action='store_true', help='ask for exact models of small instances, tested on the '
                        'smallest public instance; use with --out seeds/frontieror_{task}_{seed}_exact.json')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--run', action='store_true', help='real LLM calls')
    mode.add_argument('--smoke', action='store_true', help='fake LLM; writes into --output-dir only')
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    spec = config['task_specs'][args.task]
    if spec.get('kind') != 'frontieror':
        raise ValueError(f'{args.task} is not a FrontierOR task spec')
    # Generated instances are made from these programs (frontieror_prepare.py), so the programs never see them.
    task = FrontierORTask(args.task, {k: v for k, v in spec.items() if k != 'generated'}, 'search', smoke=args.smoke)
    if args.exact:
        if args.out == parser.get_default('out'):
            raise ValueError('--exact needs its own --out: these programs are not seeds')
        task.instances = [min(task.instances, key=lambda i: i[1].stat().st_size)]
    SampleTrimmer.hoistable_modules = frozenset(task.allowed_modules)
    for seed in args.seeds:
        run_dir = args.output_dir / args.task / str(seed)
        out = (run_dir / 'seeds.json') if args.smoke else HERE / args.out.format(task=args.task, seed=seed)
        if out.exists() and not args.force:
            raise ValueError(f'{out} exists; pass --force to replace it')
        if run_dir.exists() and any(run_dir.iterdir()):
            raise ValueError(f'{run_dir} is not empty; choose another --output-dir')
        run_dir.mkdir(parents=True, exist_ok=True)
        random.seed(seed)
        np.random.seed(seed)
        if args.smoke:
            delegate, model = FakeLLM(task), 'fake'
        else:
            from llm4ad.tools.llm.llm_api_https import HttpsApi
            load_env(args.dotenv, config.get('provider'))
            endpoint = os.environ.get('LLM4AD_API_BASE_URL') or os.environ.get('LLM4AD_API_HOST')
            model = os.environ.get('LLM4AD_API_MODEL')
            if not (endpoint and model and os.environ.get('LLM4AD_API_KEY')):
                raise ValueError('Set LLM_BASE_URL, LLM_MODEL and LLM_API_KEY (or the LLM4AD_API_* names)')
            delegate = HttpsApi(host=endpoint, model=model, key=os.environ['LLM4AD_API_KEY'],
                                max_retries=config.get('llm_retries', 1), do_auto_trim=False, **config['llm'])
        llm = BudgetedLLM(delegate, args.max_calls, run_dir / 'llm_trace.jsonl')
        seeds = make_seeds(task, llm, args.size, args.repairs, run_dir / 'attempts.jsonl',
                           ask_for=EXACT if args.exact else INIT, target=1 - 1e-4 if args.exact else 0.0)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([{'algorithm': s['algorithm'], 'code': s['code'], 'search_score': s['result']['score'],
                                    'feasible_instances': s['result']['feasible_instances'],
                                    'attempts': s['attempts']} for s in seeds], indent=1, ensure_ascii=False))
        meta = {'task': args.task, 'seed': seed, 'protocol_id': task.protocol_id, 'model': model,
                'size_wanted': args.size, 'seeds': len(seeds), 'repairs': args.repairs, 'max_calls': args.max_calls,
                'llm_calls': llm.calls, 'failed_calls': llm.failures, 'usage': llm.usage,
                'stop_reason': llm.stop_reason, 'seed_file': str(out),
                'scores': [s['result']['score'] for s in seeds]}
        (run_dir / 'meta.json').write_text(json.dumps(meta, indent=1))
        print(f'{args.task}/{seed}: {len(seeds)} of {args.size} seeds in {llm.calls} calls -> {out}', flush=True)
        if len(seeds) < args.size:
            print(f'  fewer seeds than wanted: see {run_dir / "attempts.jsonl"}', flush=True)


if __name__ == '__main__':
    main()
