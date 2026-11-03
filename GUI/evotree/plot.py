"""Matplotlib drawing of an evolution tree, used by the GUI tab (panel.py).

Reads the same run dict as the web viewer (evotree.load_run). No tkinter here, so it
also renders headless.
"""
import sys

import numpy as np
from matplotlib import patheffects
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

PATH, EDGE, INK, INK2, MUTED, SURFACE = '#b9580a', '#b5bdc9', '#10151c', '#465163', '#7a8494', '#ffffff'
SCORE_CMAP = LinearSegmentedColormap.from_list('evotree', ['#86b6ef', '#0d366b'])  # worst -> best
CATS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#4a3aa7', '#e34948']
HALO = [patheffects.withStroke(linewidth=3, foreground=SURFACE)]


def build_model(run):
    """Index nodes, find the best program, its primary-parent path, ranks and deltas."""
    meta = run['meta']
    neg = bool(meta.get('metric', {}).get('negate'))
    nodes = {}
    for n in run['nodes']:
        value = None if n['score'] is None else (-n['score'] if neg else n['score'])
        nodes[n['id']] = dict(n, value=value, kids=[], milestone=False, rank=None)
    for n in nodes.values():
        # EoH can select the same parent twice; keep each parent once
        n['parents'] = list(dict.fromkeys(p for p in n.get('parents') or [] if p in nodes and p != n['id']))
    for n in nodes.values():
        for p in n['parents']:
            nodes[p]['kids'].append(n['id'])
    better = (lambda a, b: a < b) if neg else (lambda a, b: a > b)
    best = None
    for n in sorted(nodes.values(), key=lambda n: (n.get('calls') or 0, n['id'])):
        if n['value'] is not None and (best is None or better(n['value'], best['value'])):
            n['milestone'], best = True, n
    valid = sorted((n for n in nodes.values() if n['value'] is not None), key=lambda n: n['value'], reverse=not neg)
    for i, n in enumerate(valid):
        n['rank'] = i + 1
    path, n = [], best
    while n is not None and n['id'] not in path:
        path.append(n['id'])
        n = nodes[n['parents'][0]] if n['parents'] else None
    for n in nodes.values():
        p = nodes[n['parents'][0]] if n['parents'] else None
        ok = p is not None and p['value'] is not None and n['value'] is not None
        n['delta'] = n['value'] - p['value'] if ok else None
        n['improved'] = better(n['value'], p['value']) if ok else None
    order = sorted(nodes.values(), key=lambda n: (n.get('calls') or 0, n['id']))
    keys = {'operator': 'op', 'niche': 'niche'}
    categories = {c: list(dict.fromkeys(n[k] for n in order if n.get(k) is not None and n.get('op') != 'seed'
                                        and not (k == 'niche' and n[k] < 0)))
                  for c, k in keys.items()}
    categories['niche'].sort()
    return {'meta': meta, 'nodes': nodes, 'best': best['id'] if best else None, 'path': set(path),
            'valid': len(valid), 'neg': neg, 'categories': categories}


def ancestors(model, node_id):
    out, stack = set(), [node_id]
    while stack:
        for p in model['nodes'][stack.pop()]['parents']:
            if p not in out:
                out.add(p)
                stack.append(p)
    return out


def layout(model, show_invalid=True):
    """Tidy tree on primary parents: x = depth, leaves one row apart, parents centred.

    Returns ({id: (x, y)}, position of a virtual start node or None).
    """
    nodes = model['nodes']
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 4 * len(nodes) + 200))  # long hill-climb chains

    def kids(i):
        return sorted(k for k in nodes[i]['kids'] if nodes[k]['parents'][0] == i)

    keep = set()

    def visible(i):
        n = nodes[i]
        shown = show_invalid or n['value'] is not None or n.get('op') == 'seed'
        for k in kids(i):
            shown = visible(k) or shown
        if shown:
            keep.add(i)
        return shown

    roots = sorted(i for i, n in nodes.items() if not n['parents'])
    for r in roots:
        visible(r)
    roots = [r for r in roots if r in keep]
    pos, next_row = {}, [0]

    def place(i, depth):
        ks = [k for k in kids(i) if k in keep]
        if ks:
            ys = [place(k, depth + 1) for k in ks]
            y = (ys[0] + ys[-1]) / 2
        else:
            y = next_row[0]
            next_row[0] += 1
        pos[i] = (depth, y)
        return y

    virtual = len(roots) != 1
    ys = [place(r, 1 if virtual else 0) for r in roots]
    start = (0, (ys[0] + ys[-1]) / 2) if virtual and ys else None
    return pos, start


def fmt(v):
    if v is None:
        return '-'
    a = abs(v)
    return f'{v:.0f}' if a >= 1000 else f'{v:.1f}' if a >= 100 else f'{v:.3f}' if a >= 1 else f'{v:.3g}'


def metric_name(model):
    return 'cost (lower is better)' if model['neg'] else 'score (higher is better)'


def node_colors(model, nodes, color_by):
    if color_by == 'score':
        span = max(1, model['valid'] - 1)
        return [INK2 if n['value'] is None else SCORE_CMAP(1 - (n['rank'] - 1) / span) for n in nodes]
    cats = model['categories'][color_by]
    key = 'op' if color_by == 'operator' else 'niche'
    return [CATS[cats.index(n.get(key))] if n.get(key) in cats[:len(CATS)] else MUTED for n in nodes]


def _curve(p0, p1, steps=14):
    t = np.linspace(0, 1, steps)[:, None]
    (x0, y0), (x1, y1) = p0, p1
    xm = (x0 + x1) / 2
    return ((1 - t) ** 3 * [x0, y0] + 3 * (1 - t) ** 2 * t * [xm, y0]
            + 3 * (1 - t) * t ** 2 * [xm, y1] + t ** 3 * [x1, y1])


def draw(ax, model, pos, start=None, color_by='score', selected=None):
    """Draw onto a cleared axes. Node scatters carry `.ids` for pick events."""
    ax.clear()
    ax.set_axis_off()
    nodes = model['nodes']
    if not pos:
        ax.text(0.5, 0.5, 'Waiting for samples...', ha='center', va='center', color=MUTED, transform=ax.transAxes)
        return []
    lineage = ancestors(model, selected) | {selected} if selected in nodes else set()
    segs = {'second': [], 'edge': [], 'best': [], 'lineage2': [], 'lineage': []}
    for n in nodes.values():
        if n['id'] not in pos:
            continue
        for j, p in enumerate(n['parents']):
            if p not in pos:
                continue
            if j == 0 and p in model['path'] and n['id'] in model['path']:
                kind = 'best'
            elif p in lineage and n['id'] in lineage:
                kind = 'lineage2' if j else 'lineage'
            else:
                kind = 'second' if j else 'edge'
            segs[kind].append(_curve(pos[p], pos[n['id']]))
    if start is not None:
        segs['edge'] += [_curve(start, pos[i]) for i, n in nodes.items() if not n['parents'] and i in pos]
    # PartEvo's lge quotes 2-3 programs, so second-parent links stay faint unless selected
    styles = {'second': dict(colors=EDGE, linewidths=0.8, linestyles=(0, (3, 3)), alpha=0.35, zorder=1),
              'edge': dict(colors=EDGE, linewidths=1.0, zorder=2),
              'best': dict(colors=PATH, linewidths=2.6, zorder=3),
              'lineage2': dict(colors=INK, linewidths=1.2, linestyles=(0, (3, 3)), zorder=4),
              'lineage': dict(colors=INK, linewidths=1.8, zorder=4)}
    for kind, s in segs.items():
        if s:
            ax.add_collection(LineCollection(s, **styles[kind]))

    shown = sorted((n for n in nodes.values() if n['id'] in pos), key=lambda n: n['id'])
    good = [n for n in shown if n['value'] is not None or n.get('op') == 'seed']
    bad = [n for n in shown if n not in good]
    artists = []
    if good:
        sc = ax.scatter([pos[n['id']][0] for n in good], [pos[n['id']][1] for n in good],
                        s=[90 if n['id'] == model['best'] else 46 if n['milestone'] else 26 for n in good],
                        c=node_colors(model, good, color_by),
                        edgecolors=[PATH if n['id'] in model['path'] else SURFACE for n in good],
                        linewidths=[1.8 if n['id'] in model['path'] else 0.8 for n in good],
                        zorder=5, picker=True, pickradius=6)
        sc.ids = [n['id'] for n in good]
        artists.append(sc)
    if bad:
        sc = ax.scatter([pos[n['id']][0] for n in bad], [pos[n['id']][1] for n in bad], s=16,
                        facecolors=SURFACE, edgecolors=MUTED, linewidths=1, zorder=5, picker=True, pickradius=6)
        sc.ids = [n['id'] for n in bad]
        artists.append(sc)
    if selected in pos:
        ax.scatter(*pos[selected], s=170, facecolors='none', edgecolors=INK, linewidths=2, zorder=6)
    for n in good:
        if n['milestone']:
            is_best = n['id'] == model['best']
            ax.annotate(('best ' if is_best else '') + fmt(n['value']), pos[n['id']], xytext=(0, 7),
                        textcoords='offset points', ha='center', fontsize=8 if is_best else 7,
                        color=PATH if is_best else INK2, fontweight='bold' if is_best else 'normal',
                        path_effects=HALO, zorder=7)
    if start is not None:
        ax.scatter(*start, marker='D', s=34, c=INK2, zorder=5)
        ax.annotate('start', start, xytext=(-6, 0), textcoords='offset points', ha='right', va='center',
                    fontsize=7, color=INK2, path_effects=HALO)

    xs = [p[0] for p in pos.values()] + ([start[0]] if start else [])
    ys = [p[1] for p in pos.values()]
    ax.set_xlim(min(xs) - 0.6, max(xs) + 0.6)
    ax.set_ylim(max(ys) + 1.2, min(ys) - 1.6)  # first child on top

    handles = [Line2D([], [], color=PATH, lw=2.6, label='best path'),
               Line2D([], [], color=EDGE, lw=1, ls=(0, (3, 3)), label='second parent'),
               Line2D([], [], ls='', marker='o', mfc=SURFACE, mec=MUTED, label='invalid')]
    if color_by == 'score':
        handles.insert(0, Line2D([], [], ls='', marker='o', mfc=SCORE_CMAP(1.0), mec=SURFACE, label='darker = better'))
    else:
        cats = model['categories'][color_by]
        if not cats:
            handles.insert(0, Line2D([], [], ls='', label=f'no {color_by} recorded'))
        handles[:0] = [Line2D([], [], ls='', marker='o', mfc=CATS[i], mec=SURFACE,
                              label=(f'niche {c}' if color_by == 'niche' else str(c))) for i, c in enumerate(cats[:len(CATS)])]
    ax.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.0), ncol=min(len(handles), 4),
              frameon=False, fontsize=8, handlelength=1.6, columnspacing=1.2)
    return artists
