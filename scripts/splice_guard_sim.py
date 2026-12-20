"""Splice guard: offline replay of the RTC f10 command streams with a joint-step guard at each chunk splice.

Two stages:

* `extract` (runs on the VM, CPU only, read-only; needs pyarrow): reads each episode's commanded joints
  (`robot_command.joints`), the observed joints (`robot_state.q`) and the `policy.infer` spans from the harness
  telemetry, and writes one JSON line per episode with the command stream and the call end times in sim seconds.
  The server did not log its raw chunks, so the "intended chunk" here is what was actually commanded: between two
  splices the command stream is the played part of one chunk (post-limiter, post-RTC splice index).
* `sweep` (local, numpy only): finds the splice tick of every call (the largest command step within a window
  around the call end), applies the guard at each splice and reports per setting the remaining command steps
  > 0.3 rad, the commanded joint path rate and the deviation from the intended stream.

Guard (`guard` below), at a splice tick s with last guarded command g[s-1] and intended first new action c[s]:
  a = g[s-1] + clip(c[s] - g[s-1], -limit, +limit)  per joint; offset o = a - c[s]  (the excess, negated)
  ramp: the offset decays linearly to 0 over n ticks, n = ceil(max|o| / limit) (so the ramp itself adds at most
        `limit` per tick on top of the chunk's own motion), or a fixed n if given.
  drop: the offset is kept until the next splice (the excess is never executed; the chunk is played shifted).
The next splice is computed against the guarded command, so offsets do not stack.

This is open loop: the robot's response and the next chunks (which depend on the observation) are not
re-simulated. It measures what the guard does to the command stream the policy produced, not the success rate.

Usage:
  ssh ... 'python - extract' < scripts/splice_guard_sim.py > episodes.jsonl      # on the VM
  .venv/bin/python scripts/splice_guard_sim.py sweep episodes.jsonl              # locally
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

FPS = 15.0
BIG = 0.3  # rad: the "jump" threshold used in docs/rtc-f10-attribution-20261106.md
# Splice search window around a mapped call end, sim seconds. The span->sim mapping lags: on RTC f10 all 950 jumps
# > 0.3 rad fall 0.007-0.154 s before the mapped call end, one per call (docs/splice-guard-20261106.md).
WINDOW = (-0.2, 0.1)
LIMITS = (0.05, 0.1, 0.2)
MODES = ('ramp', 'drop')


# ----------------------------------------------------------------------------------------------- guard (pure numpy)


def guard(c: np.ndarray, splices, limit: float, mode: str = 'ramp', n_ramp: int | None = None) -> np.ndarray:
    """Guarded command stream `(T, J)` from the intended stream `c` and the splice ticks (index of each new chunk's
    first played action). See the module docstring for the rule."""
    c = np.asarray(c, dtype=np.float64)
    g = c.copy()
    sset = sorted(int(s) for s in splices if 0 < int(s) < len(c))
    nxt = {s: (sset[i + 1] if i + 1 < len(sset) else len(c)) for i, s in enumerate(sset)}
    for s in sset:
        prev = g[s - 1]
        a = prev + np.clip(c[s] - prev, -limit, limit)
        o = a - c[s]
        end = nxt[s]
        if mode == 'drop':
            g[s:end] = c[s:end] + o
            continue
        if mode != 'ramp':
            raise ValueError(mode)
        mx = float(np.abs(o).max())
        n = n_ramp if n_ramp is not None else max(1, math.ceil(mx / limit - 1e-9))
        for k in range(0, min(n, end - s)):
            g[s + k] = c[s + k] + o * (1.0 - k / n)
    return g


def find_splices(cw: np.ndarray, c: np.ndarray, call_ends) -> list[int]:
    """Splice tick per call: the index i (>0) with the largest step |c[i]-c[i-1]| among commands emitted within
    WINDOW of the call end. Calls ending before the first command (the session's first call) are skipped."""
    step = np.r_[0.0, np.abs(np.diff(c, axis=0)).max(1)]
    out = []
    for te in call_ends:
        if te <= cw[0] + 1e-6:
            continue
        idx = np.nonzero((cw >= te + WINDOW[0]) & (cw <= te + WINDOW[1]))[0]
        idx = idx[idx > 0]
        if len(idx):
            out.append(int(idx[np.argmax(step[idx])]))
    return sorted(set(out))


def metrics(c: np.ndarray, g: np.ndarray, splices, dur: float) -> dict:
    sg = np.abs(np.diff(g, axis=0)).max(1)
    dev = np.abs(g - c).max(1)
    touched = dev > 1e-9
    return dict(
        big=int((sg > BIG).sum()),
        path=float(np.abs(np.diff(g, axis=0)).sum() / max(dur, 1e-6)),
        max_step=float(sg.max()) if len(sg) else 0.0,
        dev_mean=float(dev.mean()),
        dev_touched=float(dev[touched].mean()) if touched.any() else 0.0,
        dev_max=float(dev.max()),
        touched=int(touched.sum()),
        n=int(len(c)),
        clipped=int(sum(1 for s in splices if np.abs(c[s] - (g[s - 1])).max() > 0 and np.abs(g[s] - c[s]).max() > 1e-9)),
    )


# ---------------------------------------------------------------------------------------------- extract (VM side)

RUN_ROOT = '/home/jovyan/roboperst-demo/runs/molmobot-20261106/'
RUNS = {'rtc': [f'rtc-c05-hb50-w{i}' for i in range(3)], 'ref': [f'lbcal-mb-hb50-exec16-cg-f10-w{i}' for i in range(3)]}
OFF = 1793892291055535800.0  # host-wide unix - monotonic offset (docs/rtc-f10-attribution-20261106.md)


def extract():
    import glob

    import pyarrow.parquet as pq

    for kind, workers in RUNS.items():
        for w in workers:
            spans = []
            for line in open(RUN_ROOT + w + '/eval/telemetry/harness.spans.jsonl'):
                for rs in json.loads(line)['resourceSpans']:
                    for ss in rs['scopeSpans']:
                        for s in ss['spans']:
                            if s['name'] == 'policy.infer':
                                spans.append((int(s['startTimeUnixNano']), int(s['endTimeUnixNano'])))
            for pos, st in enumerate(sorted(glob.glob(RUN_ROOT + w + '/eval/*/*/static.json'))):
                d = st.rsplit('/', 1)[0] + '/'
                meta = json.load(open(st))
                q = pq.read_table(d + 'robot_state.q.parquet').to_pydict()
                cm = pq.read_table(d + 'robot_command.joints.parquet').to_pydict()
                qw = np.array(q['ts.harness.wall'], dtype=np.int64)
                qt = np.array(q['ts.harness.world']) / 1e9
                t0 = qt[0]
                cw = np.array(cm['ts.emitted.world']) / 1e9 - t0
                inside = [(a, b) for a, b in spans if qw[0] + OFF <= a <= qw[-1] + OFF]
                ends = [float(np.interp(b - OFF, qw, qt) - t0) for a, b in inside]
                print(json.dumps(dict(
                    kind=kind, worker=w, pos=pos,
                    success=str(meta['eval.success']).lower() in ('true', '1', '1.0'),
                    sim_dur=float(qt[-1] - t0), cw=np.round(cw, 4).tolist(),
                    c=np.round(np.array(cm['value'])[:, :7], 5).tolist(),
                    qt=np.round(qt - t0, 4).tolist(), q=np.round(np.array(q['value'])[:, :7], 5).tolist(),
                    call_ends=np.round(ends, 4).tolist(),
                )))


# ------------------------------------------------------------------------------------------------ sweep (local)


def load(path, paired=True):
    eps = [json.loads(l) for l in open(path)]
    if paired:  # the reference is a full run; keep the episodes the partial RTC run reached, by (worker, position)
        have = {(e['worker'][-2:], e['pos']) for e in eps if e['kind'] == 'rtc'}
        eps = [e for e in eps if e['kind'] == 'rtc' or (e['worker'][-2:], e['pos']) in have]
    for e in eps:
        for k in ('cw', 'c', 'qt', 'q', 'call_ends'):
            e[k] = np.asarray(e[k], dtype=np.float64)
        e['splices'] = find_splices(e['cw'], e['c'], e['call_ends'])
    return eps


def settings():
    yield ('none', 0.0, None)
    for lim in LIMITS:
        for mode in MODES:
            yield (mode, lim, None)
    for lim in LIMITS:
        yield ('ramp', lim, 8)


def run_setting(e, mode, lim, n, every_tick=False):
    sp = list(range(1, len(e['c']))) if every_tick else e['splices']
    if mode == 'none':
        g = e['c']
    else:
        g = guard(e['c'], sp, lim, mode, n)
    return metrics(e['c'], g, sp, e['sim_dur'])


def summarize(eps, kind, every_tick=False):
    sel = [e for e in eps if e['kind'] == kind]
    rows = []
    for mode, lim, n in settings():
        ms = [run_setting(e, mode, lim, n, every_tick) for e in sel]
        big = np.array([m['big'] for m in ms])
        rows.append(dict(
            kind=kind + ('*' if every_tick else ''), mode=mode if n is None else f'ramp{n}', limit=lim, episodes=len(sel),
            big_total=int(big.sum()), big_median=float(np.median(big)), big_mean=float(big.mean()),
            path=float(np.median([m['path'] for m in ms])),
            dev_mean=float(np.mean([m['dev_mean'] for m in ms])),
            dev_touched=float(np.mean([m['dev_touched'] for m in ms if m['touched']] or [0.0])),
            dev_max=float(max(m['dev_max'] for m in ms)),
            touched=int(sum(m['touched'] for m in ms)), ticks=int(sum(m['n'] for m in ms)),
            clipped=int(sum(m['clipped'] for m in ms)), splices=int(sum(len(e['splices']) for e in sel)),
        ))
    return rows


def coverage(eps, kind):
    """Share of the original > BIG steps that land on a detected splice tick, and gap to the observed state."""
    on, tot, gap_cmd, gap_obs = 0, 0, [], []
    for e in eps:
        if e['kind'] != kind:
            continue
        c = e['c']
        step = np.abs(np.diff(c, axis=0)).max(1)
        big = set((np.nonzero(step > BIG)[0] + 1).tolist())
        tot += len(big)
        on += len(big & set(e['splices']))
        for s in e['splices']:
            qs = np.array([np.interp(e['cw'][s], e['qt'], e['q'][:, j]) for j in range(7)])
            gap_cmd.append(float(np.abs(c[s] - c[s - 1]).max()))
            gap_obs.append(float(np.abs(c[s] - qs).max()))
    return dict(big=tot, on_splice=on, splice_step_med=float(np.median(gap_cmd)), splice_vs_obs_med=float(np.median(gap_obs)))


def sweep(path):
    eps = load(path)
    out = {'coverage': {k: coverage(eps, k) for k in ('rtc', 'ref')}, 'rows': summarize(eps, 'rtc') + summarize(eps, 'ref') + summarize(eps, 'ref', every_tick=True)}
    hdr = f"{'run':4} {'mode':6} {'lim':>5} {'big tot':>7} {'big med':>7} {'path':>6} {'dev mean':>8} {'dev tch':>8} {'dev max':>7} {'touched':>12} {'clipped':>11}"
    print(json.dumps(out['coverage']))
    print('ref* = guard applied at every tick (upper bound on what it could touch, since the reference chunk boundaries are not logged)')
    print(hdr)
    for r in out['rows']:
        print(f"{r['kind']:4} {r['mode']:6} {r['limit']:5.2f} {r['big_total']:7d} {r['big_median']:7.1f} {r['path']:6.2f} "
              f"{r['dev_mean']:8.4f} {r['dev_touched']:8.4f} {r['dev_max']:7.3f} {r['touched']:6d}/{r['ticks']:<5d} {r['clipped']:5d}/{r['splices']:<5d}")
    return out


if __name__ == '__main__':
    if len(sys.argv) >= 2 and sys.argv[1] == 'extract':
        extract()
    elif len(sys.argv) >= 3 and sys.argv[1] == 'sweep':
        res = sweep(sys.argv[2])
        if len(sys.argv) >= 4:
            json.dump(res, open(sys.argv[3], 'w'), indent=1)
    else:
        print(__doc__)
