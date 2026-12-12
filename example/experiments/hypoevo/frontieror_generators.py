"""Instance generators for FrontierOR problems, rebuilt from the public instances' metadata and data, with our own random
seeds (docs/frontieror/README.md §14). Private instances must not be reconstructed (the challenge's fair-play rule), so a
generator copies rules and never a seed from an instance file.

A generator covers more than the public instances show: they are 1-2 draws, and sizes, tightness and layouts vary
between instances in ways 1-2 draws do not tell (§14.1). sample(slug, rng, i) is the i-th instance of such a varied set.
"""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parents[2] / 'frontieror-starter/data/problems'


def op_matrix(x):
    n = x['n']
    t = np.zeros((n, n), int)
    for key, v in x['travel_times'].items():
        i, j = map(int, key.strip('()').split(','))
        t[i - 1, j - 1] = t[j - 1, i - 1] = v
    return t


def nn_tour(t):
    left, at, total = np.ones(len(t), bool), 0, 0
    left[0] = False
    while left.any():
        nxt = int(np.argmin(np.where(left, t[at], 10 ** 9)))
        total, at, left[nxt] = total + int(t[at, nxt]), nxt, False
    return total + int(t[at, 0])


def gen_op(rng, n, alpha, prizes='uniform'):
    """fischetti1998: the rules in the instances' "notes" (uniform [1, 100] times, shortest paths, t0 from a tour)."""
    t = np.triu(rng.integers(1, 101, (n, n)), 1)
    t = t + t.T
    for k in range(n):
        t = np.minimum(t, t[:, k:k + 1] + t[k:k + 1, :])
    np.fill_diagonal(t, 0)
    if prizes == 'uniform':
        p = rng.integers(1, 101, n)
    else:  # the source paper's Class III: far cities are worth more. The control: the organisers did not do this.
        p = 1 + (99 * t[0] / t[0].max()).astype(int)
    p[0] = 0
    nu = math.floor(0.95 * nn_tour(t) + 0.5)
    return {'n': n, 'alpha': alpha, 'depot': 1, 't0': math.ceil(alpha * nu), 'nu_TSP_approx': nu,
            'prizes': {str(i + 1): int(p[i]) for i in range(n)},
            'travel_times': {f'({i + 1},{j + 1})': int(t[i, j]) for i in range(n) for j in range(i + 1, n)}}


def feat_op(x):
    t = op_matrix(x)
    p = np.array([x['prizes'][str(i + 1)] for i in range(x['n'])])[1:]
    u = t[np.triu_indices(x['n'], 1)]
    return {'time mean': u.mean(), 'time sd': u.std(), 'time max': u.max(), 'prize mean': p.mean(), 'prize sd': p.std(),
            'corr(prize, depot time)': np.corrcoef(p, t[0, 1:])[0, 1], 't0': x['t0'],
            'mean time to 5 nearest': np.sort(t + 10 ** 6 * np.eye(x['n'], dtype=int), axis=1)[:, :5].mean()}


def layout_points(rng, layout, n, half_width=10.0):
    """Points of the usual routing layouts in a square around the depot. Generic choices, not fitted to an instance."""
    if layout == 'uniform':
        points = rng.uniform(-half_width, half_width, (n, 2))
    elif layout == 'clustered':
        centres = rng.uniform(-0.8 * half_width, 0.8 * half_width, (int(rng.integers(3, 7)), 2))
        points = centres[rng.integers(0, len(centres), n)] + rng.normal(0, 0.1 * half_width, (n, 2))
    elif layout == 'radial':
        angle = 2 * np.pi * rng.integers(0, 8, n) / 8 + rng.normal(0, 0.05, n)
        points = (half_width * rng.uniform(0.1, 1, n))[:, None] * np.c_[np.cos(angle), np.sin(angle)]
    elif layout == 'mixed':
        points = np.r_[layout_points(rng, 'uniform', n - n // 2, half_width),
                       layout_points(rng, 'clustered', n // 2, half_width)]
        points = points[rng.permutation(n)]
    else:
        raise ValueError(f'unknown layout {layout!r}')
    return np.clip(points, -half_width, half_width)


def gen_darp(rng, vehicles, users, horizon, capacity, ride, kind, layout):
    """cordeau2006: windows and depot times follow the statement's tightening rules (exact on both public instances)."""
    if layout == 'grid':  # pickups on a 7 x 7 grid with step 3, drop-offs a small normal step away
        cells = [(x, y) for x in range(-9, 10, 3) for y in range(-9, 10, 3)]
        pick = np.array([cells[i] for i in rng.permutation(len(cells))[:users]], float)
        drop = np.clip(pick + rng.normal(0, 0.55, pick.shape), -10, 10)
    elif layout == 'uniform':
        pick, drop = rng.uniform(-10, 10, (users, 2)), rng.uniform(-10, 10, (users, 2))
    else:
        points = layout_points(rng, layout, 2 * users)
        pick, drop = points[:users], points[users:]
    load = rng.integers(1, capacity + 1, users) if kind == 'b' else np.ones(users, int)
    service = load.astype(float) if kind == 'b' else np.full(users, 3.0)
    direct, half = np.hypot(*(pick - drop).T), users // 2
    pw, dw = np.zeros((users, 2)), np.zeros((users, 2))
    for i in range(users):
        if i < half:
            e = rng.uniform(60, horizon - 15)
            dw[i] = e, e + 15
            pw[i] = max(0, e - ride - service[i]), min(e + 15 - direct[i] - service[i], horizon)
        else:
            e = rng.uniform(0, horizon - 60)
            pw[i] = e, e + 15
            dw[i] = e + service[i] + direct[i], min(e + 15 + service[i] + ride, horizon)
    start = max(0.0, (pw[:, 0] - np.hypot(*pick.T)).min())
    end = (dw[:, 1] + service + np.hypot(*drop.T)).max()
    r = lambda v: round(float(v), 6)
    depot = {'x': 0.0, 'y': 0.0, 'earliest_time': r(start), 'latest_time': r(end), 'service_duration': 0.0, 'load': 0}
    nodes = [{'node_id': 0, **depot, 'node_type': 'origin_depot'}]
    for sign, xy, w, label, shift in ((1, pick, pw, 'pickup', users), (-1, drop, dw, 'dropoff', -users)):
        for i in range(users):
            node = i + 1 + (0 if sign > 0 else users)
            nodes.append({'node_id': node, 'x': r(xy[i, 0]), 'y': r(xy[i, 1]), 'earliest_time': r(w[i, 0]),
                          'latest_time': r(w[i, 1]), 'service_duration': float(service[i]), 'load': int(sign * load[i]),
                          'node_type': label, 'user_id': i + 1, 'paired_node': node + shift,
                          'request_type': 'outbound' if i < half else 'inbound'})
    nodes.append({'node_id': 2 * users + 1, **depot, 'node_type': 'destination_depot'})
    return {'problem_type': 'DARP', 'num_vehicles': vehicles, 'num_users': users, 'planning_horizon': horizon,
            'vehicle_capacity': capacity, 'maximum_ride_time': ride, 'set_type': kind,
            'depot_location': {'x': 0.0, 'y': 0.0}, 'num_nodes': 2 * users + 2, 'nodes': nodes,
            'cost_type': 'euclidean_distance', 'travel_time_type': 'euclidean_distance',
            'maximum_route_duration': horizon}


def feat_darp(x):
    m, nodes = x['num_users'], x['nodes']
    pick, drop = nodes[1:m + 1], nodes[m + 1:2 * m + 1]
    xy = lambda part: np.array([[a['x'], a['y']] for a in part])
    a, b = xy(pick), xy(drop)
    gaps = np.hypot(*(a[:, None] - a[None]).transpose(2, 0, 1)) + 10 ** 6 * np.eye(m)
    start = np.array([n['earliest_time'] for n in pick])
    return {'pickup-drop distance': np.hypot(*(a - b).T).mean(), 'nearest pickup distance': gaps.min(1).mean(),
            'pickup x sd': a[:, 0].std(), 'pickup y sd': a[:, 1].std(), 'mean load': np.mean([n['load'] for n in pick]),
            'window start mean': start.mean(), 'window start sd': start.std(),
            'depot start': nodes[0]['earliest_time'], 'depot end': nodes[0]['latest_time']}


DARP_L = dict(vehicles=4, users=36, horizon=540, capacity=6, ride=45, kind='b')
DARP_T = dict(vehicles=2, users=16, horizon=480, capacity=3, ride=30, kind='a')

LAYOUTS = ('uniform', 'clustered', 'grid', 'mixed', 'radial')


def gen_spp(rng, rows, cols, sizes=(2, 8), bases=0):
    """hoffman1993, (instance, planted solution's column indices). Rules read off tiny (30 rows, 25 columns): its only
    exact cover is columns 0-4, a planted partition of the rows; the other columns have 2-8 random rows; costs are
    integers 1-10. Here the columns are shuffled: one instance cannot show that the planted ones always come first, and a
    program must not depend on it. Base constraints (absent in tiny, allowed by the statement) take each rotation to one
    base with positive hours and put the bounds around the planted solution's hours, so it stays feasible."""
    lo, hi = sizes
    left, blocks = [int(r) for r in rng.permutation(rows)], []
    while left:
        k = int(rng.integers(lo, hi + 1))
        k = len(left) if len(left) - k < lo else k
        blocks.append(sorted(left[:k]))
        left = left[k:]
    extra = [sorted(int(r) for r in rng.choice(rows, int(rng.integers(lo, hi + 1)), replace=False))
             for _ in range(max(0, cols - len(blocks)))]
    columns, order = blocks + extra, rng.permutation(len(blocks) + len(extra))
    columns = [columns[k] for k in order]
    planted = sorted(int(j) for j in np.flatnonzero(order < len(blocks)))
    cost = [int(c) for c in rng.integers(1, 11, len(columns))]
    nnz = sum(map(len, columns))
    x = {'problem_type': 'SPB', 'description': 'Set Partitioning Problem with optional base constraints',
         'formulation': {'objective': 'minimize', 'constraint_type': 'equality (partition: each row covered exactly once)',
                         'variable_type': 'binary'},
         'dimensions': {'num_rows': rows, 'num_cols': len(columns),
                        'density_percent': round(100 * nnz / (rows * len(columns)), 1), 'num_nonzeroes': nnz},
         'cost_vector': cost,
         'constraint_matrix_A': {'storage_format': 'column-wise: for each column j, a sorted list of row indices i where '
                                                   'a_ij = 1', 'columns': columns},
         'has_base_constraints': False, 'base_constraints': None}
    bases = min(bases, len(planted))
    if bases:
        home = rng.integers(0, bases, len(columns))
        home[planted] = rng.permutation(np.arange(len(planted)) % bases)  # every base has a planted rotation
        hours = np.round(rng.uniform(5, 30, len(columns)), 1)
        D = np.where(np.arange(bases)[:, None] == home[None, :], hours[None, :], 0.0)
        used = D[:, planted].sum(axis=1)
        low = np.floor(100 * used * rng.uniform(0.7, 0.95, bases)) / 100
        high = np.ceil(100 * used * rng.uniform(1.05, 1.3, bases)) / 100
        x['has_base_constraints'] = True
        x['base_constraints'] = {'num_bases': bases, 'num_constraints': bases, 'D_matrix': {'rows': D.tolist()},
                                 'lower_bounds_d1': low.tolist(), 'upper_bounds_d2': high.tolist()}
    return x, planted


def spp_solution(x, chosen):
    n, chosen = x['dimensions']['num_cols'], set(chosen)
    return {'objective_value': float(sum(x['cost_vector'][j] for j in chosen)), 'selected_rotations': sorted(chosen),
            'variable_values': {str(j): float(j in chosen) for j in range(n)}}


def exact_covers(x, cap=1000):
    """Number of exact covers (ignoring base constraints), up to cap; for small instances."""
    m, cols = x['dimensions']['num_rows'], [frozenset(c) for c in x['constraint_matrix_A']['columns']]
    by_row = [[c for c in cols if r in c] for r in range(m)]
    count = 0

    def go(covered):
        nonlocal count
        if count >= cap:
            return
        if len(covered) == m:
            count += 1
            return
        r = min((r for r in range(m) if r not in covered), key=lambda r: len(by_row[r]))
        for c in by_row[r]:
            if not c & covered:
                go(covered | c)
    go(frozenset())
    return count


def feat_spp(x):
    cols, cost = x['constraint_matrix_A']['columns'], np.array(x['cost_vector'], float)
    size = np.array([len(c) for c in cols], float)
    cover = np.bincount([r for c in cols for r in c], minlength=x['dimensions']['num_rows'])
    f = {'column size mean': size.mean(), 'column size sd': size.std(), 'column size min': size.min(),
         'column size max': size.max(), 'cost mean': cost.mean(), 'cost sd': cost.std(),
         'corr(cost, size)': np.corrcoef(cost, size)[0, 1], 'rows per column / rows': size.mean() / len(cover),
         'columns per row mean': cover.mean(), 'columns per row sd': cover.std(), 'columns per row min': cover.min()}
    if len(cols) <= 60:
        f['exact covers'] = exact_covers(x)
    return f


def gen_odimcf(rng, nodes, arcs, commodities, tightness=None):
    """barnhart2000. Rules read off tiny (14 nodes, 16 arcs, 23 commodities): the arcs are a directed cycle through all
    nodes plus random extra arcs, so every commodity has a path; capacities 4-10; demands 1-3; revenue = artificial-arc
    cost = demand; physical arcs cost 0. tightness None keeps tiny's raw capacities. Otherwise they are scaled so that
    sum(demand x shortest-path arcs) / sum(capacity) equals it: tiny's capacities would be far too small for hundreds of
    commodities, and the statement says nothing about how capacity grows."""
    order = [int(v) for v in rng.permutation(nodes)]
    pairs = {(order[i], order[(i + 1) % nodes]) for i in range(nodes)}
    while len(pairs) < arcs:
        a, b = (int(v) for v in rng.integers(0, nodes, 2))
        if a != b:
            pairs.add((a, b))
    pairs = sorted(pairs)
    cap = rng.integers(4, 11, len(pairs)).astype(float)
    items = []
    for k in range(commodities):
        o, d = (int(v) for v in rng.choice(nodes, 2, replace=False))
        q = int(rng.integers(1, 4))
        items.append({'commodity_id': k, 'origin': o, 'destination': d, 'demand': q, 'revenue': q,
                      'artificial_arc_cost': q})
    if tightness is not None:
        hops = odimcf_hops(nodes, pairs)
        load = sum(c['demand'] * hops[c['origin']][c['destination']] for c in items)
        cap = np.maximum(4, np.round(cap * load / (tightness * cap.sum())))
    return {'instance_id': int(rng.integers(1, 10 ** 6)), 'scale': 'small' if tightness is None else 'large',
            'seed': int(rng.integers(1, 10 ** 6)),
            'problem_description': 'Origin-Destination Integer Multicommodity Flow (ODIMCF). Each commodity must be '
                                   'routed on exactly one path from origin to destination, or rejected via an artificial '
                                   'arc. Minimize total cost of rejected commodities (artificial arc costs).',
            'network': {'num_nodes': nodes, 'num_arcs': len(pairs), 'nodes': list(range(nodes)),
                        'arcs': [{'arc_id': i, 'from_node': a, 'to_node': b, 'capacity': int(cap[i]), 'cost': 0}
                                 for i, (a, b) in enumerate(pairs)]},
            'commodities': {'num_commodities': commodities, 'commodity_list': items}, 'objective': 'minimize',
            'formulation_notes': {
                'arc_costs': 'All original arcs have cost 0. Artificial arcs have cost equal to commodity revenue.',
                'capacity_constraints': 'Sum of demands of commodities using each arc <= arc capacity.',
                'flow_constraints': 'Each commodity assigned to exactly one path or rejected (artificial arc).',
                'integrality': 'Binary path assignment variables (unsplittable flow).'}}


def odimcf_hops(nodes, pairs):
    """Fewest arcs from every node to every node (breadth first; unreachable = nodes)."""
    out = [[] for _ in range(nodes)]
    for a, b in pairs:
        out[a].append(b)
    hops = []
    for s in range(nodes):
        dist, frontier = [nodes] * nodes, [s]
        dist[s] = 0
        while frontier:
            nxt = []
            for a in frontier:
                for b in out[a]:
                    if dist[b] == nodes and b != s:
                        dist[b] = dist[a] + 1
                        nxt.append(b)
            frontier = nxt
        hops.append(dist)
    return hops


def feat_odimcf(x):
    n, arcs, items = x['network']['num_nodes'], x['network']['arcs'], x['commodities']['commodity_list']
    pairs = [(a['from_node'], a['to_node']) for a in arcs]
    cap = np.array([a['capacity'] for a in arcs], float)
    out = np.bincount([a for a, _ in pairs], minlength=n)
    hops = odimcf_hops(n, pairs)
    d = np.array([c['demand'] for c in items], float)
    h = np.array([hops[c['origin']][c['destination']] for c in items], float)
    return {'arcs / nodes': len(arcs) / n, 'out-degree sd': out.std(), 'out-degree min': out.min(),
            'unreachable pairs': float(np.mean(np.array(hops) >= n)), 'capacity mean': cap.mean(),
            'capacity sd': cap.std(), 'capacity min': cap.min(), 'capacity max': cap.max(),
            'commodities / nodes': len(items) / n, 'demand mean': d.mean(), 'demand sd': d.std(),
            'revenue = demand': np.mean([c['revenue'] == c['demand'] for c in items]),
            'artificial = revenue': np.mean([c['artificial_arc_cost'] == c['revenue'] for c in items]),
            'commodity hops mean': h.mean(), 'tightness': float((d * h).sum() / cap.sum())}


# sum(demand x shortest-path arcs) / sum(capacity) of barnhart2000's tiny instance (feat_odimcf): 2.6018.
ODIMCF_TINY_TIGHTNESS = 2.6

# hoffman1993's large instances, one kind per slot of 20, spread evenly: 9 sparse, 5 sparse with base constraints,
# 4 dense, 2 dense with base constraints (dense 0.3, bases 0.35, the shares of the earlier random draws).
SPP_KINDS = ('sparse', 'sparse bases', 'dense', 'sparse', 'dense bases', 'sparse', 'sparse bases', 'dense', 'sparse',
             'sparse', 'sparse bases', 'sparse', 'dense', 'sparse bases', 'sparse', 'dense bases', 'sparse', 'dense',
             'sparse bases', 'sparse')
SPP_ROWS = (60, 120, 250, 400)
SPP_COLS_PER_ROW = (3, 10, 30)


def sample(slug, rng, i):
    """(label, instance): the i-th of a varied set. Every fourth one is small, for comparisons with exact solutions."""
    return sample_certified(slug, rng, i)[:2]


def sample_certified(slug, rng, i):
    """(label, instance, a feasible solution known by construction or None). The solution is never in the instance."""
    small = i % 4 == 3
    if slug == 'hoffman1993':
        # Sizes are guesses (the statement and the one public instance give none), wide on purpose: rows 20-400,
        # 1-30 columns per row, tiny's column sizes or denser ones, base constraints in about a third.
        # The kinds that decide difficulty are assigned by i, not drawn (README §21): with random draws one batch of 50
        # had 9 dense instances without bases and another 3, and the panel's failure rates moved by up to 0.20.
        # Same shares as the random draws had: a quarter small; of the large, dense 0.3 and base constraints 0.35.
        if small:
            rows = int(rng.integers(20, 41))
            cols, sizes, dense = int(rows * rng.uniform(0.8, 3)), (2, 8), False
            with_bases = (i // 4) % 3 == 2
        else:
            j = 3 * (i // 4) + i % 4  # index among the large instances
            p = j % 80
            kind = SPP_KINDS[p % 20]
            rows = SPP_ROWS[(p + p // 20) % 4]  # every slot of SPP_KINDS takes every size once in 80
            cols = min(15000, rows * SPP_COLS_PER_ROW[j % 3])
            # Dense columns make exact covers rare: a generic MIP (HiGHS, 50 s) found no feasible solution at 120 x 1200
            # with 5-18 rows per column, while it did at 250 x 7500 with tiny's 2-8 (probe of 2026-12-10).
            dense, with_bases = kind.startswith('dense'), kind.endswith('bases')
            sizes = (max(2, round(0.04 * rows)), max(8, round(0.15 * rows))) if dense else (2, 8)
        bases = int(rng.integers(1, 6)) if with_bases else 0
        x, planted = gen_spp(rng, rows, cols, sizes, bases)
        label = (f'rows {rows}{" dense" if dense else ""}{" with bases" if bases else ""}, '
                 f'cols {x["dimensions"]["num_cols"]}, sizes {sizes[0]}-{sizes[1]}, bases {bases}')
        return label, x, spp_solution(x, planted)
    if slug == 'barnhart2000':
        # Sizes are guesses too: tiny-like small networks, and 30-100 nodes with 1.2-4 arcs and 1.6-10 commodities per
        # node, capacities scaled to tiny's tightness times 0.5-1.5. Rejecting every commodity is always feasible.
        if small:
            nodes = int(rng.integers(10, 21))
            x = gen_odimcf(rng, nodes, nodes + int(rng.integers(1, 5)), int(round(nodes * rng.uniform(1.3, 2))))
        else:
            nodes = int(rng.choice([30, 50, 100]))
            x = gen_odimcf(rng, nodes, int(nodes * rng.choice([1.2, 2.6, 4])), int(nodes * rng.choice([1.6, 4, 10])),
                           tightness=ODIMCF_TINY_TIGHTNESS * float(rng.uniform(0.5, 1.5)))
        label = f'nodes {nodes}, arcs {x["network"]["num_arcs"]}, commodities {x["commodities"]["num_commodities"]}'
        return label, x, None
    if slug == 'fischetti1998':
        n, alpha = (int(rng.integers(12, 31)) if small else int(rng.choice([100, 200, 300, 500]))), float(rng.choice([0.2, 0.4, 0.6, 0.8]))
        return f'n={n}, alpha={alpha}', gen_op(rng, n, alpha), None
    if slug == 'cordeau2006':
        layout = LAYOUTS[(i // 4 + i % 4) % len(LAYOUTS)]
        if small:
            size = dict(vehicles=2, users=int(rng.choice([8, 12, 16])), horizon=480)
        else:
            size = dict(vehicles=4, users=int(rng.choice([24, 30, 36])), horizon=540)
        size.update(dict(capacity=6, ride=45, kind='b') if rng.random() < 0.7 else dict(capacity=3, ride=30, kind='a'))
        return f"{layout}, {size['users']} users, set {size['kind']}", gen_darp(rng, **size, layout=layout), None
    raise ValueError(f'no generator for {slug}')


SLUGS = ('fischetti1998', 'cordeau2006', 'hoffman1993', 'barnhart2000')


def missing_fields(slug, instance):
    """Fields of the problem's instance schema an instance lacks (the first element stands for a list's)."""
    schema = json.loads(json.loads((PUBLIC / slug / 'problem.json').read_text())['instance_schema'])
    missing = [k for k in schema if k not in instance]
    for key, value in schema.items():
        if isinstance(value, list) and value and isinstance(value[0], dict) and key in instance:
            optional = {k for k, v in value[0].items() if 'present only' in str(v)}
            missing += [f'{key}[{i}].{k}' for i, row in enumerate(instance[key]) for k in value[0]
                        if k not in row and k not in optional]
    return missing


def like(slug, instance):
    """(generator of instances with an instance's own size parameters, feature function), for compare()."""
    x = instance
    if slug == 'fischetti1998':
        return (lambda rng: gen_op(rng, x['n'], x['alpha'])), feat_op
    if slug == 'cordeau2006':
        size = dict(vehicles=x['num_vehicles'], users=x['num_users'], horizon=x['planning_horizon'],
                    capacity=x['vehicle_capacity'], ride=x['maximum_ride_time'], kind=x['set_type'],
                    layout=x.get('spatial_layout', 'uniform'))
        return (lambda rng: gen_darp(rng, **size)), feat_darp
    if slug == 'hoffman1993':
        bases = (x['base_constraints'] or {}).get('num_bases', 0) if x.get('has_base_constraints') else 0
        return (lambda rng: gen_spp(rng, x['dimensions']['num_rows'], x['dimensions']['num_cols'], bases=bases)[0]), \
            feat_spp
    if slug == 'barnhart2000':
        n = x['network']
        return (lambda rng: gen_odimcf(rng, n['num_nodes'], n['num_arcs'], x['commodities']['num_commodities'])), \
            feat_odimcf
    raise ValueError(f'no generator for {slug}')


def compare(slug, instance, count=200, seed=0):
    """Features of an instance outside the 1%-99% range of `count` generated ones: (outside, number of features)."""
    make, feat = like(slug, instance)
    rng, real = np.random.default_rng(seed), feat(instance)
    generated = [feat(make(rng)) for _ in range(count)]
    outside = {}
    for k, v in real.items():
        lo, hi = np.percentile([g[k] for g in generated], [1, 99])
        if not lo - 1e-9 <= v <= hi + 1e-9:
            outside[k] = (float(v), float(lo), float(hi))
    return outside, len(real)
