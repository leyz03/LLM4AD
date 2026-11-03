"""Evolution-tree tab for the LLM4AD GUI.

watch(log_dir) polls the run's logs every couple of seconds and redraws when they
change, so the tree grows while the method runs. Click a node for its details;
"Open in browser" starts `evotree.py serve` on the same run for the full web view.
"""
import socket
import subprocess
import sys
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from . import plot
from .evotree import HERE, find_runs, load_run


class EvoTreePanel(ttk.Frame):

    def __init__(self, master, poll_ms=2000, **kwargs):
        super().__init__(master, **kwargs)
        self.poll_ms = poll_ms
        self.run_dir = None
        self.model = None
        self.selected = None
        self._sig = None
        self._auto_limits = None
        self._server = None
        self._port = None
        self._job = None

        bar = ttk.Frame(self)
        bar.pack(fill=tk.X, padx=5, pady=(5, 0))
        ttk.Label(bar, text='Color by:').pack(side=tk.LEFT)
        self.color_by = tk.StringVar(value='score')
        color_box = ttk.Combobox(bar, state='readonly', width=9, textvariable=self.color_by,
                                 values=('score', 'operator', 'niche'))
        color_box.bind('<<ComboboxSelected>>', lambda e: self.redraw())
        color_box.pack(side=tk.LEFT, padx=(4, 10))
        self.show_invalid = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text='Show invalid', variable=self.show_invalid,
                        command=self.redraw).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(bar, text='Fit', command=self.fit, width=6).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text='Go to best', command=self.goto_best).pack(side=tk.LEFT, padx=2)
        ttk.Button(bar, text='Open in browser', command=self.open_browser).pack(side=tk.RIGHT, padx=2)
        ttk.Button(bar, text='Load run...', command=self.choose_run).pack(side=tk.RIGHT, padx=2)
        self.status = ttk.Label(self, text='Start a run, or load a log folder.', anchor='w', font=('TkDefaultFont', 10))
        self.status.pack(fill=tk.X, padx=8, pady=(4, 0))

        body = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        body.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        left, right = ttk.Frame(body), ttk.Frame(body)
        body.add(left, weight=3)
        body.add(right, weight=2)

        self.fig = Figure(figsize=(6, 4), dpi=100)
        self.fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.12)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=left)
        toolbar = NavigationToolbar2Tk(self.canvas, left, pack_toolbar=False)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.canvas.mpl_connect('pick_event', self._on_pick)

        self.text = tk.Text(right, wrap='word', width=46, padx=8, pady=6, relief='flat',
                            font=('TkDefaultFont', 10), state='disabled', cursor='arrow')
        scroll = ttk.Scrollbar(right, orient='vertical', command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.text.pack(fill=tk.BOTH, expand=True)
        self.text.tag_configure('h', font=('TkDefaultFont', 13, 'bold'))
        self.text.tag_configure('sec', font=('TkDefaultFont', 9, 'bold'), foreground=plot.MUTED, spacing1=8)
        self.text.tag_configure('k', foreground=plot.MUTED)
        self.text.tag_configure('good', foreground='#006300')
        self.text.tag_configure('bad', foreground='#c03030')
        self.text.tag_configure('best', foreground=plot.PATH)
        self.text.tag_configure('link', foreground='#2a78d6', underline=True)
        self.text.tag_configure('code', font=('TkFixedFont', 9), background='#eceff4')
        self.text.tag_bind('link', '<Enter>', lambda e: self.text.configure(cursor='hand2'))
        self.text.tag_bind('link', '<Leave>', lambda e: self.text.configure(cursor='arrow'))

        self.bind('<Destroy>', self._on_destroy)
        self.redraw()

    # ---------- data ----------
    def watch(self, run_dir):
        """Follow a run directory (it may not exist yet when a run is just starting)."""
        self.run_dir = Path(run_dir)
        self.model, self.selected, self._sig, self._auto_limits = None, None, None, None
        self._stop_server()
        self.status.config(text=f'Watching {self.run_dir.name}')
        if self._job is not None:
            self.after_cancel(self._job)
        self._poll()

    def _signature(self):
        files = sorted((self.run_dir / 'samples').glob('samples_*.json')) + [self.run_dir / 'candidates.jsonl']
        return tuple((f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in files if f.exists())

    def _poll(self):
        self._job = None
        try:
            sig = self._signature()
            if sig and sig != self._sig:
                run = load_run(self.run_dir)
                # Profilers rewrite the samples file in place; a short read means we caught it mid-write.
                if self.model is None or len(run['nodes']) >= len(self.model['nodes']):
                    self._sig = sig
                    self.model = plot.build_model(run)
                    if self.selected is None or self.selected not in self.model['nodes']:
                        self.selected = self.model['best']
                    self.redraw()
        except (OSError, ValueError, KeyError) as exc:
            self.status.config(text=f'Cannot read {self.run_dir}: {exc}')
        self._job = self.after(self.poll_ms, self._poll)

    def choose_run(self):
        start = self.run_dir.parent if self.run_dir else Path(HERE).parent / 'logs'
        folder = filedialog.askdirectory(parent=self, initialdir=str(start if start.exists() else Path.home()),
                                         title='Choose a run log folder')
        if not folder:
            return
        runs = find_runs([folder])
        if not runs:
            self.status.config(text=f'No run logs (samples/ or candidates.jsonl) under {folder}')
            return
        self.watch(runs[-1])
        if len(runs) > 1:
            self.status.config(text=f'{len(runs)} runs under that folder; showing {runs[-1].name}')

    # ---------- drawing ----------
    def _user_zoomed(self):
        return self._auto_limits is not None and (self.ax.get_xlim(), self.ax.get_ylim()) != self._auto_limits

    def redraw(self):
        view = (self.ax.get_xlim(), self.ax.get_ylim()) if self._user_zoomed() else None
        if self.model is None:
            plot.draw(self.ax, {'nodes': {}}, {})
            self._auto_limits = None
        else:
            pos, start = plot.layout(self.model, self.show_invalid.get())
            plot.draw(self.ax, self.model, pos, start, self.color_by.get(), self.selected)
            self._auto_limits = (self.ax.get_xlim(), self.ax.get_ylim())
            if view:
                self.ax.set_xlim(view[0])
                self.ax.set_ylim(view[1])
            self._update_status()
        self.canvas.draw_idle()
        self._show_detail()

    def fit(self):
        self._auto_limits = None
        self.redraw()

    def select(self, node_id):
        self.selected = node_id
        self.redraw()

    def goto_best(self):
        if self.model and self.model['best'] is not None:
            self.select(self.model['best'])

    def _on_pick(self, event):
        ids = getattr(event.artist, 'ids', None)
        if ids is not None and len(event.ind):
            self.select(ids[event.ind[0]])

    def _update_status(self):
        m = self.model
        attempts = sum(1 for n in m['nodes'].values() if n.get('op') != 'seed')
        best = m['nodes'].get(m['best'])
        text = (f"{m['meta']['label']}  ·  {m['valid']}/{attempts} valid  ·  "
                f"best {plot.fmt(best['value']) if best else '-'}{' (#%s)' % best['id'] if best else ''}")
        if m['meta'].get('lineage') == 'none':
            text += '  ·  no parents logged'
        elif m['meta'].get('lineage') == 'inferred':
            text += '  ·  parents inferred from prompts'
        self.status.config(text=text)

    def _show_detail(self):
        t = self.text
        t.configure(state='normal')
        t.delete('1.0', 'end')
        for tag in t.tag_names():
            if tag.startswith('goto'):
                t.tag_delete(tag)
        n = self.model['nodes'].get(self.selected) if self.model else None
        if n is None:
            t.insert('end', 'Click a node to see its score, idea, parents and code.', 'k')
            t.configure(state='disabled')
            return
        m = self.model
        t.insert('end', f"#{n['id']}", 'h')
        t.insert('end', f"   {n.get('op') or 'unknown operator'}")
        if n.get('niche') is not None and n['niche'] >= 0:
            t.insert('end', f"   niche {n['niche']}")
        if n['id'] == m['best']:
            t.insert('end', '   ★ current best', 'best')
        elif n['id'] in m['path']:
            t.insert('end', '   on best path', 'best')
        if n['value'] is None and n.get('op') != 'seed':
            t.insert('end', '   invalid', 'bad')
        t.insert('end', '\n')
        if n['value'] is not None:
            t.insert('end', f"\n{plot.fmt(n['value'])}", 'h')
            t.insert('end', f"  {plot.metric_name(m)}\n", 'k')
        if n['delta'] is not None:
            parent = n['parents'][0]
            sign = '+' if n['delta'] > 0 else '-'
            word = 'improved' if n['improved'] else 'same as' if n['delta'] == 0 else 'worse than'
            t.insert('end', f"{sign}{plot.fmt(abs(n['delta']))} ({word} parent #{parent})\n",
                     'good' if n['improved'] else 'bad' if n['delta'] else 'k')
        facts = []
        if n.get('rank'):
            facts.append(f"rank {n['rank']} / {m['valid']}")
        if n.get('calls') is not None:
            facts.append(f"sample {n['calls']}" if m['meta'].get('x') == 'samples' else f"LLM call {n['calls']}")
        if facts:
            t.insert('end', '  ·  '.join(facts) + '\n', 'k')
        if n.get('error'):
            t.insert('end', f"\n{n['error']}\n", 'bad')
        self._links('Parents', n['parents'])
        self._links('Children', sorted(n['kids']))
        if n.get('concept'):
            t.insert('end', '\nIDEA\n', 'sec')
            t.insert('end', n['concept'].replace('**', '').strip() + '\n')
        if n.get('reflection'):
            t.insert('end', '\nREFLECTION\n', 'sec')
            t.insert('end', n['reflection'].strip() + '\n')
        if n.get('code'):
            t.insert('end', '\nCODE\n', 'sec')
            t.insert('end', n['code'].strip() + '\n', 'code')
        t.configure(state='disabled')

    def _links(self, title, ids):
        t = self.text
        t.insert('end', f'\n{title.upper()}  ', 'sec')
        if not ids:
            t.insert('end', 'none', 'k')
        for i in ids:
            k = self.model['nodes'][i]
            tag = f'goto{i}'
            t.insert('end', f"#{i}", ('link', tag))
            # no-break space keeps each id next to its score when the line wraps
            t.insert('end', f"\u00a0{plot.fmt(k['value'])}   " if k['value'] is not None else '\u00a0invalid   ', 'k')
            t.tag_bind(tag, '<Button-1>', lambda e, i=i: self.select(i))
        t.insert('end', '\n')

    # ---------- web view ----------
    def open_browser(self):
        if self.run_dir is None or self.model is None:
            self.status.config(text='Nothing to show yet: start a run or load a log folder first.')
            return
        if self._server is None or self._server.poll() is not None:
            with socket.socket() as s:
                s.bind(('127.0.0.1', 0))
                self._port = s.getsockname()[1]
            self._server = subprocess.Popen(
                [sys.executable, str(HERE / 'evotree.py'), 'serve', str(self.run_dir), '--port', str(self._port)],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.after(800, lambda: webbrowser.open(f'http://127.0.0.1:{self._port}/'))
        else:
            webbrowser.open(f'http://127.0.0.1:{self._port}/')

    def _stop_server(self):
        if self._server is not None and self._server.poll() is None:
            self._server.terminate()
        self._server = None

    def _on_destroy(self, event):
        if event.widget is self:
            self._stop_server()
            if self._job is not None:
                self.after_cancel(self._job)
                self._job = None
