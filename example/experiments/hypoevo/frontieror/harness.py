"""FrontierOR runtime harness, written unchanged as solve.py into every problem's folder (docs/frontieror/README.md §25).

The sandbox runs `python solve.py --problem P --instance I --output O --time-limit L` and kills the process group with
SIGKILL at L seconds; a run still going then scores 0, even if it wrote a solution. This file is the same for every
problem and uses the standard library only. The folder also holds:

  candidate.py  the evolved program: solve(instance, time_limit_s) or solve(instance, time_limit_s, report)
  fallback.py   optional: a second program with the same interface, run only when the candidate has no accepted solution
  validator.py  optional: check(instance, solution) -> (feasible, objective, message)
  harness.json  "direction" (minimize or maximize) and, optionally, the timing settings of DEFAULTS

What it does, all from one parent process that never runs a program's code:
  1. Times everything from the process's exec, so interpreter start-up counts.
  2. Forks the candidate into its own process group. time_limit_s is the candidate's budget from the call. A candidate
     that takes `report` may call report(solution) at every improvement: each one reaches the parent through a pipe.
  3. Validates the solutions it receives (at most one per validate_interval_s while the candidate runs, the newest at
     the end) and keeps the best feasible one; the validator's objective replaces objective_value.
  4. At the checkpoint, if the candidate has no accepted solution, stops it and runs the fallback with the time left.
     A candidate that ends early without one (exception, crash, infeasible answer) gets the fallback at once.
  5. Stops a program that runs past its time, or that takes the process tree over memory_cap_mb, after asking it for a
     stack dump (faulthandler, SIGUSR1) that goes to stderr: kills its whole process group.
  6. Writes the best solution atomically, prints one `[harness] {json}` line to stderr and exits 0, by exit_by.

"Accepted": validated as feasible when there is a validator, otherwise a dict. With no feasible solution at all it
writes the newest solution received, the candidate's first, as a last resort. A SIGALRM timer bounds the parent
itself (a slow validator): at exit_by - 0.15 s it writes what it has.
"""
import ast
import json
import math
import os
import select
import signal
import struct
import sys
import time

VERSION = 1
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULTS = {
    'direction': None,
    'margin_frac': 0.08, 'margin_min_s': 2.0,   # exit_by = start + L - max(margin_frac * L, margin_min_s)
    'finish_s': 1.0,                             # stop_at = exit_by - finish_s: last validation and writing
    'gap_frac': 0.03, 'gap_min_s': 0.5,          # a program's budget ends this long before it is stopped
    'fallback_reserve_frac': 0.10, 'fallback_reserve_min_s': 1.0,  # checkpoint = stop_at - reserve
    'memory_cap_mb': 3600,                       # the process tree, harness included; the sandbox has 4096
    'validate_interval_s': 1.0,
    'report_interval_s': 0.5,
    'overwrite_objective': True,
    'stack_dump': True,
}
THREAD_VARIABLES = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')
POLL_S = 0.1
MEMORY_POLL_S = 0.25
DUMP_WAIT_S = 0.1     # for the stack dump of a program being stopped
ALARM_BEFORE_EXIT_S = 0.15  # the parent's own timer: write what it has and exit


class Deadline(Exception):
    pass


def on_alarm(signum, frame):
    raise Deadline()


def process_age_s():
    """Seconds since this process was exec'd: /proc/self/stat field 22 against /proc/uptime (Linux)."""
    try:
        with open('/proc/self/stat') as f:
            fields = f.read().rsplit(')', 1)[1].split()
        with open('/proc/uptime') as f:
            uptime = float(f.read().split()[0])
        return max(0.0, uptime - int(fields[19]) / os.sysconf('SC_CLK_TCK'))
    except Exception:
        return 0.5


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def plain(value):
    if hasattr(value, 'tolist'):  # numpy arrays and scalars
        return value.tolist()
    raise TypeError(f'{type(value).__name__} is not JSON serializable')


def takes_report(path):
    """Whether the module's top-level solve has a parameter named report (the parent never imports programs)."""
    try:
        with open(path) as f:
            tree = ast.parse(f.read())
    except Exception:
        return False
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == 'solve':
            args = node.args
            return 'report' in [a.arg for a in args.posonlyargs + args.args + args.kwonlyargs]
    return False


# ---------------------------------------------------------------- the forked program

def send(fd, kind, payload):
    data = json.dumps({'kind': kind, 'payload': payload}, default=plain, allow_nan=False).encode()
    data = struct.pack('!Q', len(data)) + data
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view):]


def child_main(module_name, wfd, instance, deadline, cfg, environment):
    """Runs in the forked process; never returns."""
    try:
        os.setpgid(0, 0)
    except OSError:
        pass
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    for k in THREAD_VARIABLES:  # the thread settings the parent had before it lowered its own
        if k in environment:
            os.environ[k] = environment[k]
        else:
            os.environ.pop(k, None)
    try:
        import faulthandler
        faulthandler.enable()
        faulthandler.register(signal.SIGUSR1, all_threads=True)
    except Exception:
        pass
    try:
        solve = __import__(module_name).solve
        interval = float(cfg['report_interval_s'])
        state = {'last': -math.inf, 'sending': False}

        def report(solution):
            """Hands an improved solution to the harness; never raises into the program. Calls within
            report_interval_s of the last one sent are dropped: the next call, or the return value, carries a newer
            solution."""
            now = time.monotonic()
            if state['sending'] or now - state['last'] < interval:
                return
            state['sending'] = True
            try:
                send(wfd, 'solution', solution)
                state['last'] = now
            except Exception as exc:
                try:
                    send(wfd, 'bad_report', f'{type(exc).__name__}: {exc}'[:300])
                except Exception:
                    pass
            finally:
                state['sending'] = False

        budget = max(0.05, deadline - time.monotonic())
        import inspect
        if 'report' in inspect.signature(solve).parameters:
            result = solve(instance, budget, report=report)
        else:
            result = solve(instance, budget)
        send(wfd, 'solution', result)
        send(wfd, 'done', None)
    except BaseException as exc:
        try:
            import traceback
            text = ''.join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            send(wfd, 'error', text[-1500:])
        except BaseException:
            pass
    finally:
        os._exit(0)


# ---------------------------------------------------------------- the parent

def descendants(pid):
    out, stack = [], [pid]
    while stack:
        p = stack.pop()
        out.append(p)
        try:
            for t in os.listdir(f'/proc/{p}/task'):
                with open(f'/proc/{p}/task/{t}/children') as f:
                    stack += [int(c) for c in f.read().split()]
        except (OSError, ValueError):
            pass
    return out


def memory_mb(pids, field):
    """Sum of VmRSS (cheap) or Pss (shares copy-on-write pages between parent and child, as a cgroup charges them)."""
    path, key = ('status', 'VmRSS:') if field == 'rss' else ('smaps_rollup', 'Pss:')
    total = 0
    for p in pids:
        try:
            with open(f'/proc/{p}/{path}') as f:
                total += next((int(line.split()[1]) for line in f if line.startswith(key)), 0)
        except (OSError, ValueError):
            pass
    return total / 1024


class Program:
    """One forked program and the frames it sends."""

    def __init__(self, name, module, instance, deadline, cfg, environment, started):
        self.name, self.started = name, started
        self.status, self.error, self.bad_reports, self.received = 'running', None, 0, 0
        self.first_s = self.last_s = None
        self.budget_s = round(deadline - time.monotonic(), 3)
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r)
            child_main(module, w, instance, deadline, cfg, environment)
        os.close(w)
        try:
            os.setpgid(pid, pid)
        except OSError:
            pass
        os.set_blocking(r, False)
        self.pid, self.fd, self.buffer, self.done = pid, r, bytearray(), False

    def read(self, on_frame):
        while self.fd is not None:
            try:
                chunk = os.read(self.fd, 1 << 20)
            except BlockingIOError:
                break
            except OSError:
                chunk = b''
            if not chunk:
                os.close(self.fd)
                self.fd = None
                break
            self.buffer += chunk
            while len(self.buffer) >= 8:
                (n,) = struct.unpack('!Q', self.buffer[:8])
                if len(self.buffer) < 8 + n:
                    break
                frame = bytes(self.buffer[8:8 + n])
                del self.buffer[:8 + n]
                try:
                    frame = json.loads(frame)
                except ValueError:
                    continue
                self.handle(frame, on_frame)

    def handle(self, frame, on_frame):
        kind, payload = frame.get('kind'), frame.get('payload')
        if kind == 'solution':
            now = round(time.monotonic() - self.started, 3)
            self.received += 1
            self.first_s = self.first_s if self.first_s is not None else now
            self.last_s = now
            on_frame(payload, self.name)
        elif kind == 'error':
            self.error = payload
        elif kind == 'bad_report':
            self.bad_reports += 1
            self.error = self.error or f'report() failed: {payload}'
        elif kind == 'done':
            self.done = True

    def alive(self, on_frame):
        if self.status != 'running':
            return False
        try:
            pid, code = os.waitpid(self.pid, os.WNOHANG)
        except ChildProcessError:
            pid, code = self.pid, 0
        if pid == 0:
            return True
        self.read(on_frame)  # the frames it sent before it ended decide how it ended
        self.finish(code)
        return False

    def finish(self, code):
        if self.done:
            self.status = 'returned'
        elif self.error:
            self.status = 'error'
        elif os.WIFSIGNALED(code):
            self.status = f'died_signal_{os.WTERMSIG(code)}'
        else:
            self.status = f'died_exit_{os.WEXITSTATUS(code)}' if os.WIFEXITED(code) else 'died'
        self.kill_group()

    def kill_group(self):
        for kill in (lambda: os.killpg(self.pid, signal.SIGKILL), lambda: os.kill(self.pid, signal.SIGKILL)):
            try:
                kill()
            except OSError:
                pass

    def stop(self, reason, dump, on_frame):
        """Stops a running program: stack dump on stderr first, then SIGKILL to its group; keeps frames sent before."""
        if self.status != 'running':
            return
        if dump:
            sys.stderr.write(f'[harness] stack of {self.name} at {time.monotonic() - self.started:.2f} s ({reason}):\n')
            sys.stderr.flush()
            try:
                os.kill(self.pid, signal.SIGUSR1)
                time.sleep(DUMP_WAIT_S)
            except OSError:
                pass
        self.kill_group()
        try:
            os.waitpid(self.pid, 0)
        except ChildProcessError:
            pass
        self.read(on_frame)
        self.status = reason

    def summary(self):
        out = {'status': self.status, 'budget_s': self.budget_s, 'solutions': self.received,
               'first_s': self.first_s, 'last_s': self.last_s}
        if self.error:
            out['error'] = self.error
        if self.bad_reports:
            out['bad_reports'] = self.bad_reports
        return out


class Keeper:
    """The best accepted solution so far, and the newest one of each program as a last resort."""

    def __init__(self, instance, cfg, check):
        self.instance, self.cfg, self.check = instance, cfg, check
        self.sign = -1.0 if cfg['direction'] == 'maximize' else 1.0
        self.best = None                     # (objective, solution, source)
        self.newest = {}                     # source -> newest dict received
        self.pending = {}                    # source -> newest not yet validated
        self.last_validation, self.slowest = -math.inf, 0.0
        self.validated = self.rejected = self.unknown = 0
        self.last_reject = None

    def offer(self, solution, source):
        if not isinstance(solution, dict):
            self.rejected += 1
            self.last_reject = f'{source} returned {type(solution).__name__}, not a dict'
            return
        self.newest[source] = solution
        if self.check is None:
            return
        self.pending[source] = solution
        if time.monotonic() - self.last_validation >= self.cfg['validate_interval_s']:
            self.validate(source)

    def validate(self, source):
        solution = self.pending.pop(source, None)
        if solution is None:
            return
        started = time.monotonic()
        try:
            verdict = self.check(self.instance, solution)
            feasible, objective = bool(verdict[0]), verdict[1]
            message = verdict[2] if len(verdict) > 2 else ''
        except Deadline:
            raise
        except Exception as exc:
            self.unknown += 1
            self.last_reject = f'validator raised {type(exc).__name__}: {exc}'[:300]
            return
        finally:
            self.last_validation = time.monotonic()
            self.slowest = max(self.slowest, self.last_validation - started)
        if not (feasible and finite(objective)):
            self.rejected += 1
            self.last_reject = f'{source}: {message}'[:300] if feasible is False else f'{source}: objective {objective!r}'
            return
        self.validated += 1
        if self.best is None or self.sign * objective < self.sign * self.best[0]:
            kept = dict(solution, objective_value=objective) if self.cfg['overwrite_objective'] else solution
            self.best = (objective, kept, source)

    def flush(self, until):
        for source in list(self.pending):
            if time.monotonic() + 2 * self.slowest + 0.05 < until:
                self.validate(source)

    def idle(self):
        """Validates a waiting solution when the interval has passed."""
        if self.pending and time.monotonic() - self.last_validation >= self.cfg['validate_interval_s']:
            self.validate(next(iter(self.pending)))

    def accepted(self):
        return self.best is not None if self.check is not None else bool(self.newest)

    def output(self):
        if self.best is not None:
            return self.best[1], self.best[2], True
        for source in ('candidate', 'fallback'):
            if source in self.newest:
                return self.newest[source], source, False
        return {}, None, False


def main():
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    output = args.get('--output', os.path.join(os.getcwd(), 'solution.json'))
    event = {'harness': VERSION}
    keeper, programs, peak = None, [], 0.0
    started = time.monotonic()
    try:
        cfg = dict(DEFAULTS)
        try:
            with open(os.path.join(HERE, 'harness.json')) as f:
                cfg.update(json.load(f))
        except FileNotFoundError:
            pass
        limit = float(args['--time-limit'])
        born = started - process_age_s()
        has_fallback = os.path.isfile(os.path.join(HERE, 'fallback.py'))
        margin = max(cfg['margin_frac'] * limit, cfg['margin_min_s'])
        exit_by = born + limit - margin
        stop_at = exit_by - cfg['finish_s']
        gap = max(cfg['gap_frac'] * limit, cfg['gap_min_s'])
        reserve = max(cfg['fallback_reserve_frac'] * limit, cfg['fallback_reserve_min_s']) if has_fallback else 0.0
        checkpoint = stop_at - reserve
        event.update(limit_s=limit, start_s=round(started - born, 3), exit_by_s=round(exit_by - born, 3))
        signal.signal(signal.SIGALRM, on_alarm)
        signal.setitimer(signal.ITIMER_REAL, max(0.01, exit_by - ALARM_BEFORE_EXIT_S - time.monotonic()))

        with open(args['--instance']) as f:
            instance = json.load(f)
        environment = {k: os.environ[k] for k in THREAD_VARIABLES if k in os.environ}
        reports = takes_report(os.path.join(HERE, 'candidate.py'))
        event['reports'] = reports
        candidate = Program('candidate', 'candidate', instance, (stop_at if reports else checkpoint) - gap, cfg,
                            environment, born)
        programs.append(candidate)

        # The validator is imported only after the fork, with one thread: numpy's thread pool never meets fork.
        for k in THREAD_VARIABLES:
            os.environ[k] = '1'
        check = None
        if os.path.isfile(os.path.join(HERE, 'validator.py')):
            try:
                check = __import__('validator').check
            except Exception as exc:
                event['validator_error'] = f'{type(exc).__name__}: {exc}'[:300]
        event['validator'] = check is not None
        keeper = Keeper(instance, cfg, check)
        last_memory = [-math.inf]

        def watch(program, until):
            nonlocal peak
            while program.alive(keeper.offer) and time.monotonic() < until:
                ready, _, _ = select.select([program.fd] if program.fd is not None else [], [], [],
                                            max(0.0, min(POLL_S, until - time.monotonic())))
                if not ready and program.fd is None:
                    time.sleep(min(POLL_S, max(0.0, until - time.monotonic())))
                program.read(keeper.offer)
                keeper.idle()
                if time.monotonic() - last_memory[0] >= MEMORY_POLL_S:
                    last_memory[0] = time.monotonic()
                    pids = descendants(os.getpid())
                    used = memory_mb(pids, 'rss')
                    if used > cfg['memory_cap_mb']:
                        used = memory_mb(pids, 'pss')
                    peak = max(peak, used)
                    if used > cfg['memory_cap_mb']:
                        program.stop('stopped_memory', cfg['stack_dump'], keeper.offer)
            program.read(keeper.offer)

        watch(candidate, checkpoint)
        if candidate.status == 'running':
            keeper.flush(checkpoint + 0.5)
            if keeper.accepted():
                watch(candidate, stop_at)
            elif has_fallback:
                candidate.stop('stopped_for_fallback', cfg['stack_dump'], keeper.offer)
        if candidate.status == 'running':
            candidate.stop('stopped_at_deadline', cfg['stack_dump'], keeper.offer)
        keeper.flush(stop_at)

        if has_fallback and not keeper.accepted() and time.monotonic() < stop_at - 0.1:
            fallback = Program('fallback', 'fallback', instance, stop_at - min(gap, 0.25 * (stop_at - time.monotonic())),
                               cfg, environment, born)
            programs.append(fallback)
            watch(fallback, stop_at)
            if fallback.status == 'running':
                fallback.stop('stopped_at_deadline', cfg['stack_dump'], keeper.offer)
        keeper.flush(exit_by - 0.3)
    except Deadline:
        event['harness_error'] = 'deadline'
    except BaseException as exc:
        event['harness_error'] = f'{type(exc).__name__}: {exc}'[:300]
    finally:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0)
        except Exception:
            pass
        for program in programs:
            if program.status == 'running':
                program.kill_group()
                program.status = 'stopped_by_harness_error'
        solution, source, checked = keeper.output() if keeper is not None else ({}, None, False)
        try:
            tmp = output + '.tmp'
            with open(tmp, 'w') as f:
                json.dump(solution, f, default=plain, allow_nan=False)
            os.replace(tmp, output)
        except Exception as exc:
            event['write_error'] = f'{type(exc).__name__}: {exc}'[:300]
        event.update(source=source, validated=checked, objective=solution.get('objective_value'),
                     programs={p.name: p.summary() for p in programs}, peak_mb=round(peak, 1),
                     wall_s=round(process_age_s(), 3))
        if keeper is not None:
            event.update(validations=keeper.validated, rejected=keeper.rejected, unknown=keeper.unknown,
                         last_reject=keeper.last_reject, slowest_validation_s=round(keeper.slowest, 3))
        try:
            sys.stderr.write('[harness] ' + json.dumps(event, default=str) + '\n')
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(0)


if __name__ == '__main__':
    main()
