"""Stall detection and kicks for the MolmoBot route (`--model.stall_kick`, docs/stage-src-stallkick-20261109.md).

A stall is an episode where the arm parks and stays near-static to the timeout, the commanded chunks reproducing the
current pose call after call. fork-2's same-episode taxonomy of #22 found 14 of the 32 place failures are stalls; the
hypothesis is a static attractor of the history-conditioned policy (current frame == history frame -> no motion).

`StallDetector` runs per session at call time. A call is a stall call when, over the last `n` calls (this one
included):

- each returned chunk's commanded range (max over the 7 joints of max - min over the chunk's rows) is below
  `eps_cmd` (`use_cmd`);
- each call's observed joints differ from the previous call's by less than `eps_state` (max over joints; `use_state`),
  so the window's first call needs a call before it;
- the gripper command is the same on every row of every chunk in the window;
- this is not the session's first call;
- and it is not a carry: the gripper is closed (commanded or observed) and the last chunk moved (range >= `eps_cmd`).

The carry rule only matters with `use_cmd=False`; with the command criterion on, a moving last chunk already fails it.
After a trigger the window clears, so the next trigger needs `n` fresh static calls.
"""

from collections import deque
from dataclasses import dataclass
import math

import numpy as np

STALL_KICKS = ('off', 'detect', 'nohist', 'noise', 'nudge')


def chunk_range(joints: np.ndarray) -> float:
    """Max over the 7 joints of (max - min) over the chunk's rows, rad; 0 for an empty chunk."""
    joints = np.asarray(joints, dtype=np.float64)
    if joints.size == 0:
        return 0.0
    j = joints[:, :7]
    return float(np.max(j.max(axis=0) - j.min(axis=0)))


def grip_command(grip: np.ndarray) -> float | None:
    """The chunk's gripper command if every row has the same one, else None (the gripper changes inside)."""
    grip = np.asarray(grip, dtype=np.float64).reshape(-1)
    if grip.size == 0 or not np.all(grip == grip[0]):
        return None
    return float(grip[0])


@dataclass
class CallRecord:
    call: int  # 0-based call index in the session
    cmd: float  # chunk_range of the returned chunk, rad
    state_delta: float | None  # max|joints - previous call's joints|, rad; None on the session's first call
    grip: float | None  # grip_command of the chunk
    closed: bool  # gripper closed: commanded at the chunk's end, or observed


class StallDetector:
    """Per-session stall detector (see the module docstring)."""

    def __init__(self, n: int = 3, eps_cmd: float = 0.02, eps_state: float = 0.02, use_cmd: bool = True,
                 use_state: bool = True):
        if n < 1:
            raise ValueError(f'stall_n must be >= 1, got {n!r}')
        if not (eps_cmd > 0 and eps_state > 0):
            raise ValueError(f'stall eps must be positive, got {eps_cmd!r}, {eps_state!r}')
        if not (use_cmd or use_state):
            raise ValueError('stall detection needs at least one of the command and state criteria')
        self.n, self.eps_cmd, self.eps_state = int(n), float(eps_cmd), float(eps_state)
        self.use_cmd, self.use_state = bool(use_cmd), bool(use_state)
        self.window: deque[CallRecord] = deque(maxlen=self.n)
        self.prev_state: np.ndarray | None = None

    def observe(self, call: int, joints: np.ndarray, grip: np.ndarray, state: np.ndarray,
                closed: bool) -> list[CallRecord] | None:
        """Record call `call` (its chunk's joints `(T, 7)`, grip `(T,)`, observed joints `state`); returns the
        window's records if this call completes a stall, else None."""
        state = np.asarray(state, dtype=np.float64).reshape(-1)[:7]
        delta = None if self.prev_state is None else float(np.max(np.abs(state - self.prev_state)))
        self.prev_state = state
        rec = CallRecord(call, chunk_range(joints), delta, grip_command(grip), bool(closed))
        self.window.append(rec)
        if self.is_stall():
            return list(self.window)
        return None

    def is_stall(self) -> bool:
        w = self.window
        if not w or w[-1].call == 0 or len(w) < self.n:
            return False
        last = w[-1]
        if last.closed and last.cmd >= self.eps_cmd:  # a carry: never kick
            return False
        if self.use_cmd and any(r.cmd >= self.eps_cmd for r in w):
            return False
        if self.use_state and any(r.state_delta is None or r.state_delta >= self.eps_state for r in w):
            return False
        grips = {r.grip for r in w}
        return None not in grips and len(grips) == 1

    def reset(self) -> None:
        """Clear the window (after a kick); the previous state stays, so the next call still has its delta."""
        self.window.clear()


def nudge_joints(joints: np.ndarray, grip: np.ndarray, state: np.ndarray, direction: np.ndarray, size: float,
                 step: float) -> tuple[np.ndarray, np.ndarray] | None:
    """Prepend a small joint-space move to a static chunk (`stall_kick='nudge'`).

    `direction` (7,) is scaled so its largest joint moves `size` rad. The move ramps from the observed joints to
    `state + delta` in `ceil(size / step)` ticks; the chunk then plays shifted by `delta`, so the arm holds the nudged
    pose instead of stepping back. The gripper keeps the chunk's first command during the ramp. Returns None when
    the direction is (near) zero.
    """
    direction = np.asarray(direction, dtype=np.float64).reshape(-1)[:7]
    scale = float(np.max(np.abs(direction))) if direction.size else 0.0
    if not scale > 1e-3:
        return None
    delta = direction / scale * size
    start = np.asarray(state, dtype=np.float64).reshape(-1)[:7]
    ticks = max(1, math.ceil(size / step - 1e-9))
    ramp = start[None, :] + delta[None, :] * (np.arange(1, ticks + 1) / ticks)[:, None]
    joints = np.asarray(joints, dtype=np.float64)
    grip = np.asarray(grip, dtype=np.float64).reshape(-1)
    g0 = grip[:1] if grip.size else np.zeros(1)
    return (np.concatenate([ramp, joints[:, :7] + delta[None, :]], axis=0),
            np.concatenate([np.repeat(g0, ticks), grip]))


def fmt_window(records: list[CallRecord]) -> str:
    """`cmd=[..] dq=[..] grip=g` for the trigger log line."""
    cmd = ','.join(f'{r.cmd:.4f}' for r in records)
    dq = ','.join('-' if r.state_delta is None else f'{r.state_delta:.4f}' for r in records)
    return f'calls={records[0].call}..{records[-1].call} cmd=[{cmd}] dq=[{dq}] grip={records[-1].grip:g}'
