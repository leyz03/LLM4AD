"""Pre-registered post-hoc diagnostics for budget-scaling runs (see PLAN_budget150.md).

Reads run logs only and re-evaluates stored candidate programs offline on the
fixed search/test splits. It never calls an LLM and never feeds test scores
back into search. Incomplete runs are analysed but flagged.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from run_experiment import task_for  # sets minimal-import mode before llm4ad
from llm4ad.base import SecureEvaluator
from llm4ad.method.hypoevo.hypoevo import normalized_result

HYPO_METHODS = {'hypoevo', 'no_memory', 'no_hypothesis', 'no_failures', 'no_partition',
                'no_reflection', 'no_summary', 'no_cross'}
TOKEN_CHECKPOINTS = [100_000, 200_000, 400_000, 700_000]
ROUTING = {'tsp', 'cvrp'}
# What "cost" (minus the evaluator score) means per task; lower is better for all.
COST = {'tsp': 'mean tour length', 'cvrp': 'mean tour length', 'tsp_eohs': 'mean gap to LKH',
        'mec': 'mean log(q / q_base) against the strongest human baseline'}
STRONG_WINS = 12  # >=12/16 paired wins: one-sided sign test p≈0.038


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha(code):
    return hashlib.sha256(code.encode()).hexdigest()


def offline_timeout(config, task, split):
    """Routing tasks scale the test timeout by test/search instance count so every instance gets the
    search-time budget (PLAN_budget150.md deviation log); other tasks set their own per split."""
    t = config['task']
    if task in ROUTING:
        return t['timeout'] if split == 'search' else t['timeout'] * t['test_instances'] / t['train_instances']
    return task_for(config, task, split).timeout_seconds


class OfflineScores:
    """Cached offline evaluation keyed by (task, split, code hash, timeout)."""

    def __init__(self, config, cache_path):
        self.config, self.path = config, Path(cache_path)
        self.timeouts = {(task, split): offline_timeout(config, task, split)
                         for task in config['tasks'] for split in ('search', 'test')}
        # Entries written before timeouts were recorded used the unscaled task timeout.
        self.cache = {(r['task'], r['split'], r['sha'], r.get('timeout', config['task'].get('timeout'))): r['result']
                      for r in read_jsonl(self.path)}
        self.evaluators, self.lock = {}, threading.Lock()

    def _evaluator(self, task, split):
        with self.lock:
            if (task, split) not in self.evaluators:
                evaluation = task_for(self.config, task, split)
                evaluation.timeout_seconds = self.timeouts[task, split]
                self.evaluators[task, split] = SecureEvaluator(evaluation)
            return self.evaluators[task, split]

    def key(self, task, split, code):
        return task, split, sha(code), self.timeouts[task, split]

    def get(self, task, split, code):
        return self.cache.get(self.key(task, split, code))

    def ensure(self, jobs, workers):
        todo = {self.key(t, s, c): c for t, s, c in jobs if self.key(t, s, c) not in self.cache}

        def work(item):
            (task, split, digest, timeout), code = item
            result = normalized_result(self._evaluator(task, split).evaluate_program(code))
            with self.lock:
                self.cache[task, split, digest, timeout] = result
                with self.path.open('a') as f:
                    f.write(json.dumps({'task': task, 'split': split, 'sha': digest, 'timeout': timeout,
                                        'result': result}, allow_nan=False) + '\n')

        print(f'offline evaluations: {len(todo)} new, {len(self.cache)} cached', flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(work, todo.items()))


def classify_error(error):
    if not error:
        return None
    e = error.lower()
    if 'code block' in e:
        return 'format_code_block'
    if 'syntaxerror' in e:
        return 'syntax'
    if any(k in e for k in ('template entry', 'signature', 'import', 'top level', 'dunder',
                            'builtin', 'decorator')):
        return 'interface_gate'
    if 'timed_out' in e or 'timeout' in e:
        return 'timeout_or_crash'
    if any(k in e for k in ('infeasible', 'capacity', 'incomplete route', 'integer node',
                            'depot', 'nonpositive')):
        return 'invalid_action'
    if 'generation_interrupted' in e:
        return 'budget_interrupted'
    return 'runtime_error'


def call_kind(record):
    messages = record.get('messages') or []
    system = messages[0]['content'] if messages and messages[0].get('role') == 'system' else ''
    if system.startswith('You propose'):
        return 'reflection'
    if system.startswith('Summarize empirical'):
        return 'summary'
    if system.startswith('You design executable'):
        return 'generation'
    return 'eoh'


def tokens(code):
    return set(re.findall(r'[A-Za-z_]\w*|\d+\.?\d*|\S', code))


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def run_timeline(run_dir, method):
    """Unified candidate timeline: id, calls after generation, tokens, code, score."""
    rows = []
    for c in read_jsonl(run_dir / 'candidates.jsonl'):
        if method in HYPO_METHODS:
            score = c['result'].get('score')
            rows.append({'id': c['id'], 'calls': c['calls'], 'tokens': c.get('total_tokens'),
                         'code': c['code'], 'score': score, 'operator': c['operator'],
                         'parent_ids': c['parent_ids'], 'error': c['result'].get('error'),
                         'metadata_errors': c['result'].get('metadata', {}).get('errors', []),
                         'instance_scores': c['result'].get('instance_scores') or None,
                         'niche': c.get('niche'), 'retained': c.get('retained')})
        else:
            rows.append({'id': c['id'], 'calls': c['calls'], 'tokens': c.get('total_tokens'),
                         'code': c['code'], 'score': c['score'], 'operator': 'eoh',
                         'parent_ids': [], 'error': None if c['score'] is not None else 'eoh_invalid',
                         'metadata_errors': [], 'instance_scores': None, 'niche': None,
                         'retained': None})
    return rows


def best_until(seed, timeline, key, limit):
    """Search-set winner using HypoEvo's rule: strict improvement, earliest wins ties."""
    best = seed
    for c in timeline:
        if c[key] is None or c[key] > limit:
            break
        if c['score'] is not None and c['score'] > best['score']:
            best = c
    return best


def vector(instance_scores):
    return np.array([instance_scores[k] for k in sorted(instance_scores)]) if instance_scores else None


def diagnose_run(config, run_dir, task, method, seed, scores):
    result = json.loads((run_dir / 'result.json').read_text()) if (run_dir / 'result.json').exists() else {}
    train = task_for(config, task, 'search')
    seed_code = train.baseline_program()
    seed_search = scores.get(task, 'search', seed_code)
    seed_test = scores.get(task, 'test', seed_code)
    seed_cand = {'id': 0, 'code': seed_code, 'score': seed_search['score'], 'calls': 0, 'tokens': 0,
                 'instance_scores': seed_search.get('instance_scores')}
    timeline = run_timeline(run_dir, method)
    for c in timeline:  # EoH is scalar-only: recover per-instance vectors offline.
        if c['score'] is not None and c['instance_scores'] is None:
            c['instance_scores'] = (scores.get(task, 'search', c['code']) or {}).get('instance_scores')
    test_cost = lambda code: -scores.get(task, 'test', code)['score'] if scores.get(task, 'test', code) and \
        scores.get(task, 'test', code)['score'] is not None else None
    nn_test = -seed_test['score']
    row = {'task': task, 'method': method, 'seed': seed, 'status': result.get('status', 'missing'),
           'calls': result.get('llm_calls'), 'total_tokens': (result.get('usage') or {}).get('total_tokens'),
           'attempts': len(timeline), 'valid': sum(c['score'] is not None for c in timeline),
           'nn_test_cost': nn_test}
    # D1 anytime curves by calls and by tokens.
    anytime = []
    for cp in config.get('diagnostic_checkpoints', [config['max_calls']]):
        reached = (row['calls'] or 0) >= cp
        w = best_until(seed_cand, timeline, 'calls', cp)
        anytime.append({'task': task, 'method': method, 'seed': seed, 'axis': 'calls', 'budget': cp,
                        'reached': reached, 'winner_id': w['id'], 'search_cost': -w['score'],
                        'test_cost': test_cost(w['code']),
                        'tokens_at_budget': max([c['tokens'] or 0 for c in timeline if c['calls'] <= cp],
                                                default=0)})
    if all(c['tokens'] is not None for c in timeline):
        for cp in config.get('token_checkpoints', TOKEN_CHECKPOINTS):
            reached = (row['total_tokens'] or 0) >= cp
            w = best_until(seed_cand, timeline, 'tokens', cp)
            anytime.append({'task': task, 'method': method, 'seed': seed, 'axis': 'tokens', 'budget': cp,
                            'reached': reached, 'winner_id': w['id'], 'search_cost': -w['score'],
                            'test_cost': test_cost(w['code']) if reached else None,
                            'tokens_at_budget': cp})
    final = best_until(seed_cand, timeline, 'calls', float('inf'))
    row.update(final_search_cost=-final['score'], final_test_cost=test_cost(final['code']),
               final_best_id=final['id'], final_best_call=final['calls'])
    row['test_gain_vs_nn_pct'] = (100 * (nn_test - row['final_test_cost']) / nn_test
                                  if row['final_test_cost'] is not None else None)
    # D11 stagnation: when new search-bests appear.
    running, events, best_ids = seed_cand['score'], [], set()
    for c in timeline:
        if c['score'] is not None and c['score'] > running:
            running = c['score']
            events.append(c['calls'])
            best_ids.add(c['id'])
    row['new_best_events'] = len(events)
    row['longest_gap_calls'] = max(np.diff([0, *events, row['calls'] or 0]).tolist(), default=None)
    # D2 search->test generalization over all valid candidates.
    valid = [c for c in timeline if c['score'] is not None]
    row['test_eval_failures'] = sum(test_cost(c['code']) is None for c in valid)
    pairs = [(-c['score'], test_cost(c['code'])) for c in valid]
    pairs = [p for p in pairs if p[1] is not None]
    if len(pairs) >= 5:
        from scipy.stats import spearmanr
        row['search_test_spearman'] = float(spearmanr(*zip(*pairs)).statistic)
        oracle = min(p[1] for p in pairs + [(0, nn_test)])
        row['oracle_test_cost'] = oracle
        row['selection_regret'] = (row['final_test_cost'] - oracle) if row['final_test_cost'] else None
    # D4/D6 waste: behaviour duplicates, repeats of failed ideas, failure taxonomy.
    seen_vectors, earlier, failed_codes = [], [], []
    if seed_cand['instance_scores']:
        seen_vectors.append(vector(seed_cand['instance_scores']))
    behav_dup = near_dup = repeat_failed = 0
    for c in timeline:
        t = tokens(c['code']) if c['code'] else set()
        if t and any(jaccard(t, e) >= 0.9 for e in earlier):
            near_dup += 1
        if t and any(jaccard(t, e) >= 0.9 for e in failed_codes):
            repeat_failed += 1
        v = vector(c['instance_scores']) if c['score'] is not None else None
        if v is not None:
            if any(len(u) == len(v) and np.allclose(u, v, atol=1e-9) for u in seen_vectors):
                behav_dup += 1
            seen_vectors.append(v)
        if t:
            earlier.append(t)
    row.update(behaviour_duplicate_rate=behav_dup / max(1, len(valid)),
               near_code_duplicate_rate=near_dup / max(1, len(timeline)))
    failures = Counter(classify_error(c['error']) for c in timeline if c['score'] is None)
    row['failures'] = dict(failures)
    row['metadata_error_candidates'] = sum(bool(c['metadata_errors']) for c in timeline)
    half = (row['calls'] or config['max_calls']) / 2
    for name, part in (('early', [c for c in timeline if c['calls'] <= half]),
                       ('late', [c for c in timeline if c['calls'] > half])):
        row[f'valid_rate_{name}'] = sum(c['score'] is not None for c in part) / max(1, len(part))
    # D5 cost by call kind and prompt growth.
    trace = read_jsonl(run_dir / 'llm_trace.jsonl')
    kinds = defaultdict(list)
    for r in trace:
        kinds[call_kind(r)].append(r.get('usage') or {})
    row['calls_by_kind'] = {k: len(v) for k, v in kinds.items()}
    row['prompt_tokens_by_kind'] = {k: mean(u.get('prompt_tokens', 0) for u in v) for k, v in kinds.items()}
    prompts = [(r.get('usage') or {}).get('prompt_tokens', 0) for r in trace]
    q = max(1, len(prompts) // 4)
    row['prompt_tokens_first_quarter'] = mean(prompts[:q]) if prompts else None
    row['prompt_tokens_last_quarter'] = mean(prompts[-q:]) if prompts else None
    row['http_retries'] = sum(max(0, r.get('http_requests', 1) - 1) for r in trace)
    row['candidates_per_call'] = len(timeline) / max(1, row['calls'] or 1)
    # D3/D8/D9 hypothesis signal, memory and operator credit (HypoEvo family only).
    trials = []
    if method in HYPO_METHODS:
        by_id = {c['id']: c for c in timeline}
        failed_set = []
        for t in read_jsonl(run_dir / 'trials.jsonl'):
            c = by_id.get(t['id'], {})
            ev = t['evidence']
            code_tokens = tokens(c.get('code') or '')
            trials.append({
                'task': task, 'method': method, 'seed': seed, 'id': t['id'], 'operator': t['operator'],
                'calls': c.get('calls'), 'phase': 'early' if (c.get('calls') or 0) <= half else 'late',
                'status': ev['status'], 'delta': ev.get('delta'), 'wins': ev.get('wins'),
                'losses': ev.get('losses'),
                'strong_improved': ev['status'] == 'improved' and (ev.get('wins') or 0) >= STRONG_WINS,
                'hypothesis_registered': t['hypothesis'] is not None,
                'eligible': t.get('hypothesis_test_eligible'),
                'repeats_failed_code': bool(code_tokens) and any(jaccard(code_tokens, f) >= 0.9
                                                                 for f in failed_set),
                'evidence_ids': c.get('evidence_ids'), 'summary_version_used': c.get('summary_version_used'),
                'niche': c.get('niche'), 'retained': c.get('retained'),
                'new_best': t['id'] in best_ids,
            })
            if ev['status'] in {'regressed', 'invalid_child'} and code_tokens:
                failed_set.append(code_tokens)
        row['repeat_failed_rate'] = (sum(t['repeats_failed_code'] for t in trials) / len(trials)
                                     if trials else None)
        # D10 lineage of the final best.
        depth, ops, node = 0, [], by_id.get(final['id'])
        while node and node['parent_ids']:
            depth, ops = depth + 1, ops + [node['operator']]
            node = by_id.get(node['parent_ids'][0])
        row['best_lineage_depth'], row['best_lineage_ops'] = depth, dict(Counter(ops))
        # D7 population and niches.
        pops = read_jsonl(run_dir / 'population.jsonl')
        if pops:
            last = pops[-1]
            row['active_partitions'] = last['active_partitions']
            row['pop_full_fraction'] = mean(len(p['members']) >= config['population_size'] for p in pops)
            row['niche_occupancy'] = dict(Counter(m[1] for m in last['members']))
            member_vectors = [vector(by_id[m[0]]['instance_scores']) if m[0] in by_id else
                              vector(seed_cand['instance_scores']) for m in last['members']]
            member_vectors = [v for v in member_vectors if v is not None]
            if len(member_vectors) >= 3:
                corr = np.corrcoef(np.vstack(member_vectors))
                row['pop_behaviour_mean_corr'] = float(np.nanmean(corr[np.triu_indices(len(corr), 1)]))
            row['best_niche'] = by_id.get(final['id'], {}).get('niche')
        summaries = [r for r in trace if call_kind(r) == 'summary']
        row['summary_calls'] = len(summaries)
        row['summary_failures'] = sum('<summary>' not in (r.get('response') or '') for r in summaries)
    return row, anytime, trials


def agg(values):
    values = [v for v in values if v is not None]
    if not values:
        return '—'
    return f'{mean(values):.4f} ± {stdev(values):.4f}' if len(values) > 1 else f'{values[0]:.4f}'


def rate(items, pred):
    items = list(items)
    return f'{sum(map(pred, items)) / len(items):.3f} ({sum(map(pred, items))}/{len(items)})' if items else '—'


def write_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in r.items()}
                         for r in rows)


def report(config, runs, anytime, trials, out):
    tasks, methods = config['tasks'], config['methods']
    L = ['# Budget-scaling diagnostics', '',
         f"Backend `{config['backend']}`; {config['max_calls']} calls/run"
         + (f", {config['max_total_tokens']:,} tokens/run" if config.get('max_total_tokens') else '')
         + f"; seeds {config['seeds']}. Cost (lower is better), mean ± sd over seeds: "
         + '; '.join(f'{t}: {COST[t]}' for t in tasks) + '. NN is the task baseline program. '
         'Test scores are computed offline after search and were never visible to search.', '']
    L += ['Offline timeouts: ' + '; '.join(f'{t} search {offline_timeout(config, t, "search"):g}s, '
                                         f'test {offline_timeout(config, t, "test"):g}s' for t in tasks)
          + f". Search-valid candidates that still fail on test: {sum(r['test_eval_failures'] for r in runs)}.", '']
    for r in runs:
        if r.get('source'):
            L += [f"Cell {r['task']}/{r['method']}/{r['seed']} uses run `{r['source']}` "
                  f"(pre-registered primary; runner status `{r['runner_status']}`).", '']
    incomplete = [f"{r['task']}/{r['method']}/{r['seed']}:{r['status']}" for r in runs
                  if r['status'] not in ('completed', 'search_completed')]
    if incomplete:
        L += [f'**Incomplete runs (analysed from partial logs, excluded nowhere else):** {", ".join(incomplete)}', '']
    L += ['## D1 Anytime test cost of the search-selected winner (by LLM calls)', '',
          '| Task | Method | ' + ' | '.join(str(c) for c in config['diagnostic_checkpoints']) + ' |',
          '|---|---|' + '---:|' * len(config['diagnostic_checkpoints'])]
    for t in tasks:
        for m in methods:
            cells = [agg([a['test_cost'] for a in anytime if a['task'] == t and a['method'] == m and
                          a['axis'] == 'calls' and a['budget'] == cp and a['reached']])
                     for cp in config['diagnostic_checkpoints']]
            L.append(f'| {t} | {m} | ' + ' | '.join(cells) + ' |')
    L += ['', 'Paired vs `hypoevo` at the final budget (same seed): mean cost difference (method − hypoevo), '
          'seeds where the method is better.', '', '| Task | Method | Δ test cost | method better |', '|---|---|---:|---:|']
    for t in tasks:
        ref = {r['seed']: r['final_test_cost'] for r in runs if r['task'] == t and r['method'] == 'hypoevo'}
        for m in methods:
            if m == 'hypoevo':
                continue
            d = [r['final_test_cost'] - ref[r['seed']] for r in runs if r['task'] == t and r['method'] == m
                 and r['final_test_cost'] is not None and ref.get(r['seed']) is not None]
            L.append(f'| {t} | {m} | {agg(d)} | {sum(x < 0 for x in d)}/{len(d)} |')
    L += ['', '## D1b Token-matched test cost (runs that reached the token budget)', '',
          '| Task | Method | ' + ' | '.join(f'{c // 1000}k' for c in config.get('token_checkpoints', TOKEN_CHECKPOINTS)) + ' |',
          '|---|---|' + '---:|' * len(config.get('token_checkpoints', TOKEN_CHECKPOINTS))]
    for t in tasks:
        for m in methods:
            cells = []
            for cp in config.get('token_checkpoints', TOKEN_CHECKPOINTS):
                xs = [a for a in anytime if a['task'] == t and a['method'] == m and a['axis'] == 'tokens'
                      and a['budget'] == cp and a['reached']]
                cells.append(f"{agg([a['test_cost'] for a in xs])} [n={len(xs)}]" if xs else '—')
            L.append(f'| {t} | {m} | ' + ' | '.join(cells) + ' |')
    L += ['', '## D2 Search→test generalization and D11 stagnation', '',
          '| Task | Method | final test | gain vs NN % | Spearman(search,test) | selection regret | '
          'new-best events | call of final best |', '|---|---|---:|---:|---:|---:|---:|---:|']
    for t in tasks:
        for m in methods:
            rs = [r for r in runs if r['task'] == t and r['method'] == m]
            L.append(f"| {t} | {m} | {agg([r['final_test_cost'] for r in rs])} | "
                     f"{agg([r['test_gain_vs_nn_pct'] for r in rs])} | "
                     f"{agg([r.get('search_test_spearman') for r in rs])} | "
                     f"{agg([r.get('selection_regret') for r in rs])} | "
                     f"{agg([r['new_best_events'] for r in rs])} | {agg([r['final_best_call'] for r in rs])} |")
    L += ['', '## D3 Hypothesis signal: paired outcome of each child vs its primary parent', '',
          f'`strong` = improved with ≥{STRONG_WINS}/16 instance wins. Rates are over trials with a comparable '
          'paired evaluation (improved/regressed/unchanged); `valid` is over all trials.', '',
          '| Task | Method | phase | trials | valid | improved | strong | unchanged |',
          '|---|---|---|---:|---:|---:|---:|---:|']
    for t in tasks:
        for m in [m for m in methods if m in HYPO_METHODS]:
            for phase in ('all', 'early', 'late'):
                ts = [x for x in trials if x['task'] == t and x['method'] == m and phase in ('all', x['phase'])]
                comp = [x for x in ts if x['status'] in {'improved', 'regressed', 'unchanged'}]
                L.append(f"| {t} | {m} | {phase} | {len(ts)} | {rate(ts, lambda x: x['status'] != 'invalid_child')} | "
                         f"{rate(comp, lambda x: x['status'] == 'improved')} | "
                         f"{rate(comp, lambda x: x['strong_improved'])} | "
                         f"{rate(comp, lambda x: x['status'] == 'unchanged')} |")
    L += ['', '## D9 Operator credit (all HypoEvo-family runs pooled per method)', '',
          '| Task | Method | operator | trials | improved | strong | new best |', '|---|---|---|---:|---:|---:|---:|']
    for t in tasks:
        for m in [m for m in methods if m in HYPO_METHODS]:
            for op in sorted({x['operator'] for x in trials if x['task'] == t and x['method'] == m}):
                ts = [x for x in trials if x['task'] == t and x['method'] == m and x['operator'] == op]
                comp = [x for x in ts if x['status'] in {'improved', 'regressed', 'unchanged'}]
                L.append(f"| {t} | {m} | {op} | {len(ts)} | {rate(comp, lambda x: x['status'] == 'improved')} | "
                         f"{rate(comp, lambda x: x['strong_improved'])} | {sum(x['new_best'] for x in ts)} |")
    L += ['', '## D4/D6 Waste and failures', '',
          '| Task | Method | cand/call | valid early | valid late | behaviour dup | near-code dup | '
          'repeat failed | failures |', '|---|---|---:|---:|---:|---:|---:|---:|---|']
    for t in tasks:
        for m in methods:
            rs = [r for r in runs if r['task'] == t and r['method'] == m]
            fails = sum((Counter(r['failures']) for r in rs), Counter())
            L.append(f"| {t} | {m} | {agg([r['candidates_per_call'] for r in rs])} | "
                     f"{agg([r['valid_rate_early'] for r in rs])} | {agg([r['valid_rate_late'] for r in rs])} | "
                     f"{agg([r['behaviour_duplicate_rate'] for r in rs])} | "
                     f"{agg([r['near_code_duplicate_rate'] for r in rs])} | "
                     f"{agg([r.get('repeat_failed_rate') for r in rs])} | {dict(fails)} |")
    L += ['', '## D5 Cost', '', '| Task | Method | total tokens | prompt tok first ¼ | prompt tok last ¼ | '
          'HTTP retries | mean prompt tokens by call kind |', '|---|---|---:|---:|---:|---:|---|']
    for t in tasks:
        for m in methods:
            rs = [r for r in runs if r['task'] == t and r['method'] == m]
            kinds = defaultdict(list)
            for r in rs:
                for k, v in r['prompt_tokens_by_kind'].items():
                    kinds[k].append(v)
            L.append(f"| {t} | {m} | {agg([r['total_tokens'] for r in rs])} | "
                     f"{agg([r['prompt_tokens_first_quarter'] for r in rs])} | "
                     f"{agg([r['prompt_tokens_last_quarter'] for r in rs])} | {sum(r['http_retries'] for r in rs)} | "
                     f"{ {k: round(mean(v)) for k, v in kinds.items()} } |")
    L += ['', '## D7/D8/D10 Population, summary and lineage (HypoEvo family)', '',
          '| Task | Method | active niches | pop full frac | behaviour corr | best lineage depth | '
          'summary calls / failed |', '|---|---|---:|---:|---:|---:|---:|']
    for t in tasks:
        for m in [m for m in methods if m in HYPO_METHODS]:
            rs = [r for r in runs if r['task'] == t and r['method'] == m]
            L.append(f"| {t} | {m} | {agg([r.get('active_partitions') for r in rs])} | "
                     f"{agg([r.get('pop_full_fraction') for r in rs])} | "
                     f"{agg([r.get('pop_behaviour_mean_corr') for r in rs])} | "
                     f"{agg([r.get('best_lineage_depth') for r in rs])} | "
                     f"{sum(r.get('summary_calls', 0) for r in rs)} / {sum(r.get('summary_failures', 0) for r in rs)} |")
    L += ['', 'Descriptive diagnostics only; five seeds do not establish significance. '
          'Paired improvements are not causal proof of a hypothesis mechanism.']
    (out / 'DIAGNOSTICS.md').write_text('\n'.join(L) + '\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output_dir', type=Path)
    p.add_argument('--jobs', type=int, default=8, help='parallel offline evaluations')
    p.add_argument('--use-run', action='append', default=[], metavar='TASK/METHOD/SEED=RELPATH',
                   help='analyse a preserved run directory (relative to output_dir) for one cell')
    args = p.parse_args()
    root = args.output_dir.resolve()
    config = json.loads((root / 'resolved_config.json').read_text())
    out = root / 'diagnostics'
    out.mkdir(exist_ok=True)
    scores = OfflineScores(config, out / 'offline_scores.jsonl')
    overrides = dict(item.split('=', 1) for item in args.use_run)
    cells = [(t, m, s, root / overrides.get(f'{t}/{m}/{s}', f'{t}/{m}/{s}'))
             for t in config['tasks'] for m in config['methods'] for s in config['seeds']]
    cells = [c for c in cells if (c[3] / 'candidates.jsonl').exists()]
    jobs = []
    for t, m, s, d in cells:
        seed_code = task_for(config, t, 'search').baseline_program()
        jobs += [(t, 'search', seed_code), (t, 'test', seed_code)]
        for c in run_timeline(d, m):
            if c['score'] is not None:
                jobs.append((t, 'test', c['code']))
                if c['instance_scores'] is None:
                    jobs.append((t, 'search', c['code']))
    scores.ensure(jobs, args.jobs)
    runs, anytime, trials = [], [], []
    for t, m, s, d in cells:
        r, a, tr = diagnose_run(config, d, t, m, s, scores)
        if f'{t}/{m}/{s}' in overrides:
            r['source'], r['runner_status'] = overrides[f'{t}/{m}/{s}'], r['status']
            if r['status'] == 'incomplete' and r['calls'] == config['max_calls']:
                r['status'] = 'search_completed'
        runs.append(r)
        anytime += a
        trials += tr
    write_csv(out / 'runs.csv', runs)
    write_csv(out / 'anytime.csv', anytime)
    write_csv(out / 'trials.csv', trials)
    report(config, runs, anytime, trials, out)
    print(f'wrote {out / "DIAGNOSTICS.md"} ({len(runs)} runs)')


if __name__ == '__main__':
    main()
