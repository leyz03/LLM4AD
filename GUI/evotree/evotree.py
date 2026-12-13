"""Evolution-tree viewer for LLM4AD search runs.

    python GUI/evotree/evotree.py build RUN [RUN ...] -o evotree.html
    python GUI/evotree/evotree.py serve RUN [RUN ...] --port 8765

RUN is a run directory, or any directory above run directories, such as
outputs/budget150/tsp. Two log formats are read: run_experiment.py's
candidates.jsonl, and the samples/samples_*.json written by LLM4AD's profilers
(the GUI's runs under GUI/logs). Set-aside directories whose names start with '_'
are skipped during discovery unless passed explicitly.

`build` writes one self-contained HTML file. `serve` re-reads the logs on every
poll, so the page follows a run in progress; it binds to 127.0.0.1, so on a
cluster forward the port (ssh -L 8765:localhost:8765 <login node>).

For FrontierOR runs each node also shows which instances failed and why (the per-instance results in
candidates.jsonl), and for hypoevo_hard the hard-constraint decisions in gates.jsonl (G2 admission, G4 champion
challenge, G3 counterexamples); the program the run returned (best.py) is marked.

Lineage comes from parent_ids in candidates.jsonl. Older EoH/PartEvo runs did not
record it; for those, parents are inferred from which earlier programs appear
verbatim in the generating prompt (llm_trace.jsonl), and the page says so.
"""
import argparse
import ast
import http.server
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_SLOT = '/*EVOTREE_DATA*/null'
LIVE_SLOT = '/*EVOTREE_LIVE*/false'
# Routing scores are negated mean tour lengths; show the length itself.
METRICS = {'tsp': {'name': '平均路径长度', 'negate': True},
           'cvrp': {'name': '平均路径长度', 'negate': True}}
# Whitespace-free phrases from the EoH and PartEvo prompt templates, checked in order,
# to name the operator of runs that did not log it.
OPERATOR_SIGNATURES = [
    ('butcanbemotivatedfromthem', 'e2'), ('totallydifferentformfromthegivenones', 'e1'),
    ('canbeamodifiedversionofthealgorithmprovided', 'm1'), ('differentparametersettings', 'm2'),
    ('creativecomputerscientist', 'init'), ('analyzeapreviousalgorithmicattempt', 're'),
    ('evolveandimproveaspecificalgorithm', 'se'), ('specializinginalgorithmicsynthesis', 'cn'),
    ('modifyabaselinealgorithmbyidentifying', 'lge'),
]


def read_jsonl(path):
    if not path.exists():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a run in progress may have a half-written last line
    return rows


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def finite(x):
    return float(x) if isinstance(x, (int, float)) and math.isfinite(x) else None


def profiler_samples(run_dir):
    files = (Path(run_dir) / 'samples').glob('samples_*~*.json')
    return sorted(files, key=lambda f: int(re.findall(r'\d+', f.name)[0]))


def is_run(p):
    return (p / 'candidates.jsonl').exists() or bool(profiler_samples(p))


def find_runs(paths):
    runs = []
    for p in map(Path, paths):
        if is_run(p):
            runs.append(p)
            continue
        found = {c.parent for c in p.rglob('candidates.jsonl')}
        found |= {s.parent.parent for s in p.rglob('samples/samples_*~*.json')}
        runs += sorted(r for r in found if not any(part.startswith('_') for part in r.relative_to(p).parts))
    return runs


def flatten(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return '\n'.join(flatten(c) for c in content)
    if isinstance(content, dict):
        return flatten(content.get('content') or content.get('text') or '')
    return ''


def body_key(code):
    """Whitespace-free function body without its docstring, as it appears in prompts."""
    try:
        fn = next(n for n in ast.parse(code).body if isinstance(n, ast.FunctionDef))
    except (SyntaxError, StopIteration, TypeError):
        return None
    body = fn.body
    if len(body) > 1 and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
        body = body[1:]
    key = re.sub(r'\s+', '', '\n'.join(code.splitlines()[body[0].lineno - 1:fn.end_lineno]))
    return key if len(key) >= 40 else None


def infer_parents(nodes, trace):
    """Parents = earlier programs quoted in the generating prompt, in prompt order.

    PartEvo's lge prompt also quotes the niche-local and global elites it learns from;
    those count as parents here, as they do in PartEvo's own parent_ids.
    """
    prompts = {int(r['call_id']): re.sub(r'\s+', '', flatten(r.get('messages')) + str(r.get('prompt') or ''))
               for r in trace if str(r.get('call_id', '')).isdigit()}
    latest = {}  # body key -> latest earlier id (duplicates resolve to the newest copy)
    for n in nodes:
        prompt = prompts.get(n['calls'] or -1, '')
        hits = sorted((prompt.find(k), i) for k, i in latest.items() if k in prompt)
        n['parents'] = [i for _, i in hits]
        if n['op'] is None:
            n['op'] = next((op for sig, op in OPERATOR_SIGNATURES if sig in prompt), 'i1' if prompt else None)
        key = body_key(n['code'] or '')
        if key:
            latest[key] = n['id']


def load_profiler_run(run_dir):
    """samples/samples_<a>~<b>.json from LLM4AD's ProfilerBase; ids are sample orders."""
    rows = [r for f in profiler_samples(run_dir) for r in (read_json(f) or [])]
    order_of = {r.get('sample_num', r['sample_order']): r['sample_order'] for r in rows}
    nodes = []
    for r in rows:
        score = r.get('score')
        if isinstance(score, list):  # multi-objective: show the first objective
            score = score[0] if score else None
        nodes.append({'id': int(r['sample_order']), 'op': r.get('operator'), 'niche': r.get('niche'),
                      'parents': [order_of[p] for p in r.get('parents') or [] if p in order_of],
                      'score': finite(score), 'concept': r.get('algorithm'),
                      'code': r.get('program') or r.get('function'), 'calls': int(r['sample_order'])})
    meta = {'label': run_dir.name, 'path': str(run_dir), 'task': None, 'method': None, 'seed': None,
            'status': 'completed' if (run_dir / 'population' / 'end.json').exists() else None,
            'llm_calls': None, 'tokens': None, 'search_score': None, 'test_score': None, 'baseline_test': None,
            'lineage': 'recorded' if any('parents' in r for r in rows) else 'none',
            'metric': {'name': 'score', 'negate': False}, 'x': 'samples'}
    return {'meta': meta, 'nodes': nodes}


MAX_LISTED = 24  # failed instances, or names in a gate decision, kept per candidate


def failure_text(run):
    """One failed instance's status and message, e.g. 'timeout: still running at the time limit of 60 s'."""
    if not isinstance(run, dict):
        return str(run)[:200]
    status, message = str(run.get('status') or ''), str(run.get('message') or '')
    text = message if message.lower().startswith(status.lower()) else f'{status}: {message}' if message else status
    return text[:200]


def read_gates(path):
    """HypoEvo's hard-constraint decisions (gates.jsonl, written by hypoevo_hard): ({candidate id: [decision, ...]},
    {"G2 rejected": count, ...}). Long lists are cut to MAX_LISTED; a decision's dict of counts (G4 fallback) is kept
    only as its size."""
    by_id, counts = {}, {}
    for row in read_jsonl(path):
        if not isinstance(row, dict) or 'id' not in row or 'gate' not in row:
            continue
        entry = {}
        for k, v in row.items():
            if k == 'id':
                continue
            if isinstance(v, list):
                entry[k] = v[:MAX_LISTED] + (['…'] if len(v) > MAX_LISTED else [])
            elif isinstance(v, dict):
                entry[k + '_n'] = len(v)
            else:
                entry[k] = v
        try:
            by_id.setdefault(int(row['id']), []).append(entry)
        except (TypeError, ValueError):
            continue
        key = f"{row['gate']} {row.get('decision')}"
        counts[key] = counts.get(key, 0) + 1
    return by_id, counts


def load_run(run_dir):
    run_dir = Path(run_dir)
    if not (run_dir / 'candidates.jsonl').exists():
        return load_profiler_run(run_dir)
    rows = read_jsonl(run_dir / 'candidates.jsonl')
    result = read_json(run_dir / 'result.json')
    trials = {int(t['id']): t for t in read_jsonl(run_dir / 'trials.jsonl')}
    gates, gate_counts = read_gates(run_dir / 'gates.jsonl')
    parts = run_dir.resolve().parts
    task = result.get('task') or next((p for p in parts if p in METRICS), None)
    nodes, prev_tokens = [], 0
    for row in rows:
        res = row.get('result') if isinstance(row.get('result'), dict) else {}
        total = row.get('total_tokens') or 0
        node = {'id': int(row['id']), 'parents': [int(p) for p in row.get('parent_ids') or []],
                'op': row.get('operator'), 'niche': row.get('niche'),
                'score': finite(res.get('score') if 'result' in row else row.get('score')),
                'error': res.get('error'), 'concept': row.get('concept'), 'code': row.get('code'),
                'calls': row.get('calls'), 'tokens': row.get('step_tokens', total - prev_tokens),
                'eval_s': finite(row.get('eval_seconds')), 'retained': row.get('retained'),
                'reflection': row.get('reflection')}
        prev_tokens = total
        inst = res.get('instances')
        if isinstance(inst, dict) and inst:  # per-instance results (FrontierOR tasks): which instances failed, and why
            failed = sorted(k for k, v in inst.items() if not isinstance(v, dict) or v.get('status') != 'ok')
            node.update(instances=len(inst), fails=failed,
                        fail_msgs={k: failure_text(inst[k]) for k in failed[:MAX_LISTED]})
        if node['id'] in gates:
            node['gates'] = gates[node['id']]
        trial = trials.get(node['id'])
        if trial:
            node['hypothesis'] = trial.get('hypothesis')
            ev = trial.get('evidence')
            if isinstance(ev, dict):
                node['evidence'] = {k: ev.get(k) for k in ('status', 'delta', 'wins', 'losses')}
        nodes.append(node)
    lineage = 'recorded' if any('parent_ids' in r for r in rows) else 'none'
    if lineage == 'none' and (run_dir / 'llm_trace.jsonl').exists():
        infer_parents(nodes, read_jsonl(run_dir / 'llm_trace.jsonl'))
        lineage = 'inferred'
    # Parents that were never logged as candidates (HypoEvo's seed program, id 0).
    known = {n['id'] for n in nodes}
    for row in rows:
        for pid, ps in zip(row.get('parent_ids') or [], row.get('parent_scores') or []):
            if pid not in known:
                known.add(pid)
                nodes.insert(0, {'id': pid, 'parents': [], 'op': 'seed', 'niche': None, 'score': finite(ps),
                                 'concept': '初始程序：最近可行邻居（代码未写入日志）', 'code': None, 'calls': 0})
    # The program the run returned (best.py): with hard constraints it need not be the top score (a rejected program
    # can score higher than the stand-in that was kept).
    final_id = None
    if (run_dir / 'best.py').exists():
        final_code = (run_dir / 'best.py').read_text().strip()
        final = next((n for n in sorted(nodes, key=lambda n: n['id']) if (n.get('code') or '').strip() == final_code), None)
        if final is not None:
            final['final'], final_id = True, final['id']
    test = result.get('test') or {}
    base = result.get('baseline_test') or {}
    # Label runs from their task directory down, e.g. tsp/partevo/2024.
    label = '/'.join(parts[parts.index(task):]) if task in parts else run_dir.name
    meta = {'label': label, 'path': str(run_dir), 'task': task, 'method': result.get('method'),
            'seed': result.get('seed'), 'status': result.get('status', 'running'),
            'llm_calls': result.get('llm_calls'), 'tokens': (result.get('usage') or {}).get('total_tokens'),
            'stop_reason': result.get('stop_reason'), 'search_score': finite(result.get('search_score')),
            'test_score': finite(test.get('score')), 'baseline_test': finite(base.get('score')),
            'lineage': lineage, 'metric': METRICS.get(task, {'name': 'score', 'negate': False}),
            'gate_counts': gate_counts, 'final_id': final_id}
    if meta['llm_calls'] is None and nodes:
        meta['llm_calls'] = max(n['calls'] or 0 for n in nodes)
        meta['tokens'] = rows[-1].get('total_tokens') if rows else None
    return {'meta': meta, 'nodes': nodes}


def load_all(paths):
    return [load_run(r) for r in find_runs(paths)]


def page(data=None, live=False, standalone=True):
    """viewer.html is a body fragment; standalone adds the document prologue it lacks."""
    html = (HERE / 'viewer.html').read_text()
    payload = json.dumps(data, ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
    html = html.replace(DATA_SLOT, payload).replace(LIVE_SLOT, 'true' if live else 'false')
    return '<!doctype html>\n<html lang="zh-CN">\n<meta charset="utf-8">\n' + html if standalone else html


def serve(paths, host, port):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.split('?')[0] == '/data.json':
                body, kind = json.dumps(load_all(paths), ensure_ascii=False).encode(), 'application/json'
            elif self.path.split('?')[0] in ('/', '/index.html'):
                body, kind = page(None, live=True).encode(), 'text/html; charset=utf-8'
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type', kind)
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer((host, port), Handler)
    print(f'Serving {len(find_runs(paths))} run(s) at http://{host}:{port}/  (Ctrl-C to stop)', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build', help='write a self-contained HTML file')
    b.add_argument('runs', nargs='+')
    b.add_argument('-o', '--output', type=Path, default=Path('evotree.html'))
    s = sub.add_parser('serve', help='serve a live-updating page')
    s.add_argument('runs', nargs='+')
    s.add_argument('--host', default='127.0.0.1')
    s.add_argument('--port', type=int, default=8765)
    args = parser.parse_args(argv)
    if not find_runs(args.runs):
        parser.error('no run directories (candidates.jsonl or samples/samples_*.json) found under the given paths')
    if args.cmd == 'build':
        data = load_all(args.runs)
        args.output.write_text(page(data))
        print(f'Wrote {args.output} ({len(data)} run(s), {args.output.stat().st_size / 1e6:.1f} MB)')
    else:
        serve(args.runs, args.host, args.port)
    return 0


if __name__ == '__main__':
    sys.exit(main())
