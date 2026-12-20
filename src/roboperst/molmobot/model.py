"""MolmoBot-DROID as a Positronic `Model`.

The model mirrors the policy Ai2 evaluates MolmoBot-DROID with in MolmoSpaces (`SynthVLAPolicy` with
`FrankaState8ClampAbsPosConfig` in `olmo/eval/configure_molmo_spaces.py`):

- Images are two frames per camera, `obs_step_delta=8` control steps apart, ordered
  `[exo_{t-8}, exo_t, wrist_{t-8}, wrist_t]`. The first call of an episode has no history and sends
  `[exo_t, wrist_t]`, as the reference does. The reference executes 8 actions per call, so the frame from
  8 steps ago is the frame of the previous call; this model keeps that frame per session.
- The state is the 7 arm joints and the raw first Robotiq finger position (0 open, about 0.82 closed).
- The output is 16 absolute joint targets plus a gripper command in 0..255. The gripper is clamped to
  0 or 255 at 128. Each arm step is scaled so its largest joint change is at most 0.2 rad. The reference
  measures that change against the observed joints before every step; a chunk is planned ahead here, so
  step 0 is measured against the observed joints and step k against step k-1.

Loading streams bf16 safetensors shards straight to the GPU (see `scripts/convert_molmobot_bf16.py`). The
upstream loader `torch.load`s the 20 GB float32 file into CPU RAM; this one keeps CPU memory to a few GB.
"""

import json
import logging
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
from positronic.offboard.spec import Model
from positronic.policy.codecs import ACTION

from roboperst import molmobot as mb
from roboperst.molmobot import inpaint as rtc_inpaint
from roboperst.molmobot import shims
from roboperst.molmobot import stall as stall_mod

log = logging.getLogger(__name__)

# Positronic reports the grip as clip(first_finger_qpos / GRIPPER_QPOS_CLOSED, 0, 1).
GRIPPER_QPOS_CLOSED = 0.824033
ROBOTIQ_CLOSED = 255.0
INDEX = 'model.safetensors.index.json'

# Frame size Positronic's MolmoSpaces adapter renders; used only for warmup.
WARM_IMAGE_SHAPE = (352, 624, 3)


def clamp_gripper(cmd: np.ndarray) -> np.ndarray:
    """The reference clamp: above 128 closes fully, else opens. Returns positronic's grip in {0, 1}."""
    return np.where(np.asarray(cmd) > 128, 1.0, 0.0)


def limit_joint_steps(joints: np.ndarray, start: np.ndarray, max_delta: float | None) -> np.ndarray:
    """Scale each step of a `(T, 7)` joint plan so no joint moves more than `max_delta` from the previous one.

    Step 0 is measured against `start`, the observed joints. Scaling keeps the step's direction.
    """
    joints = np.asarray(joints, dtype=np.float64).copy()
    if max_delta is None:
        return joints
    prev = np.asarray(start, dtype=np.float64)
    for t in range(joints.shape[0]):
        delta = joints[t] - prev
        scale = np.max(np.abs(delta)) / max_delta
        if scale > 1:
            joints[t] = prev + delta / scale
        prev = joints[t]
    return joints


# Franka joint velocity limit 2.175 rad/s (joints 1-4; 2.61 on 5-7) at 15 Hz: the per-tick step cap of `play_speed`.
FRANKA_MAX_STEP = 2.175 / 15


def _path_point(knots: np.ndarray, s: float) -> np.ndarray:
    """The piecewise-linear path through `knots` at position `s`; knot `k` sits at `s = k - 1`."""
    x = min(max(s + 1.0, 0.0), len(knots) - 1.0)
    lo = int(math.floor(x + 1e-9))
    lo = min(lo, len(knots) - 1)
    hi = min(lo + 1, len(knots) - 1)
    w = x - lo
    return knots[lo] * (1.0 - w) + knots[hi] * w


def speed_up(joints: np.ndarray, grip: np.ndarray, start: np.ndarray, factor: float,
             max_step: float | None = FRANKA_MAX_STEP) -> tuple[np.ndarray, np.ndarray, int]:
    """Replay a `(T, 7)` joint plan `factor` times faster along the same path (`--model.play_speed`).

    The path runs piecewise-linearly from `start` (the observed joints, position -1) through `joints[0..T-1]`
    (positions 0..T-1). Tick `j` of the output advances the position by `factor` (row `j` at `(j + 1) * factor - 1`),
    so a 16-action chunk plays in `ceil(16 / factor)` ticks and ends exactly on `joints[-1]`. The gripper takes the
    command of the nearest input row (`grip[round(s)]`), not an interpolation.

    `max_step` caps the joint change per tick: when a tick at `factor` would move any joint more than `max_step`
    from the previous output row, that tick advances only as far as the cap allows (found by bisection), but never
    less than 1 (the original speed). The speed-up is clipped, the path is not: every output row lies on the input
    path, and steps that already exceed the cap at 1x stay as they were.

    Returns `(joints (T', 7), grip (T',), capped)`, with `capped` the number of ticks the cap slowed below `factor`.
    `factor = 1` returns the input unchanged.
    """
    joints = np.asarray(joints, dtype=np.float64)
    grip = np.asarray(grip, dtype=np.float64)
    n = len(joints)
    if factor == 1.0 or n == 0:
        return joints.copy(), grip.copy(), 0
    knots = np.concatenate([np.asarray(start, dtype=np.float64)[None, :7], joints], axis=0)
    end = n - 1.0
    s, prev = -1.0, knots[0]
    out_j, out_g, capped = [], [], 0
    while s < end - 1e-9:
        hi = min(s + factor, end)
        target = _path_point(knots, hi)
        if max_step is not None and float(np.max(np.abs(target - prev))) > max_step + 1e-12:
            lo = min(s + 1.0, end)
            if lo < hi and float(np.max(np.abs(_path_point(knots, lo) - prev))) <= max_step:
                for _ in range(40):  # largest position in [lo, hi] within the cap
                    mid = 0.5 * (lo + hi)
                    if float(np.max(np.abs(_path_point(knots, mid) - prev))) <= max_step:
                        lo = mid
                    else:
                        hi = mid
            hi = lo
            capped += 1
            target = _path_point(knots, hi)
        s, prev = hi, target
        out_j.append(target)
        out_g.append(grip[min(max(int(math.floor(s + 0.5 + 1e-9)), 0), n - 1)])
    return np.asarray(out_j), np.asarray(out_g), capped


# A pure pick prompt: "pick up the X." with no place / put / on / in clause (`--model.play_speed_pick`).
# Provisional rule (fork-2 Task U will fix the exact one): the prompt starts with "pick up", and the rest has no
# "and", "place", "put", "on", "onto", "in", "into" or "next to" word.
# fork-2's Task U rule (2026-11-07): "pick up [the|a|an] <object>[.]", where the object has no stop word and no
# . , ; inside. It selects pick@31 59/59 and pick@21 57/57 on the board (116/320, 0 FP / 0 FN), 13/50 on HB50 and
# 100/100 on lbhb-pick100. Doubtful phrasings fall back to play_speed (the safe direction).
_PURE_PICK = re.compile(
    r'^\s*pick up (?:the |a |an )?(?P<obj>(?:(?!\b(?:and|then|place|put|on|onto|in|into|inside|next|to|near|beside)\b)'
    r'[^.,;])+?)\s*\.?\s*$', re.IGNORECASE)


def is_pure_pick(task: str) -> bool:
    """True for "pick up the X." prompts with no place / put / on / in / next-to clause (see `_PURE_PICK`)."""
    return bool(_PURE_PICK.match(task or ''))


# An open prompt (`--model.play_speed_open`): the word "open" at the start, so a session that `close_next_to` sends
# to MolmoBot as an open task gets the open speed. Stage2-suite-v2 fix 2f widens it like the router's `_CLOSE`: "open"
# at the start after punctuation or a "please", or pulling or sliding something "open". "place the cup in the open
# drawer" and "pick up the can opener" stay non-open. None of the 320 board prompts changes (a test checks it).
_OPEN = re.compile(r'^\W*(?:please\s+)?open\b|\b(?:pull|slide)\b.*\bopen\b', re.IGNORECASE)


def is_open_prompt(task: str) -> bool:
    """True for open prompts: "open" at the start, or "pull / slide ... open" (see `_OPEN`)."""
    return bool(_OPEN.search(task or ''))


def guard_splice(joints: np.ndarray, prefix: np.ndarray, d: int, limit: float) -> tuple[np.ndarray, float]:
    """Ramp the splice of a new chunk in from the last commanded action before it (docs/splice-guard-20261106.md).

    `joints[d]` is the first action of the new chunk that the robot plays; the command before it is `prefix[d - 1]`,
    from the previous chunk. `limit_joint_steps` measures step 0 against the joints observed at call time, so it does
    not bound this step (the 0.4-1.8 rad single-tick A<->B jumps of RTC f10, docs/rtc-f10-attribution-20261106.md).

    The rule (ramp mode): the first played action moves at most `limit` per joint from `prefix[d - 1]`; the offset
    `o` this leaves against the chunk decays linearly to 0 over `n = ceil(max|o| / limit)` ticks, with one `n` for
    all joints, so the played stream returns exactly to the chunk after `n` ticks (or at the chunk's end). A splice
    already within `limit` is unchanged. Rows before `d` (never played) are unchanged.

    Returns the guarded joints and the pre-guard splice step `max|joints[d] - prefix[d - 1]|` (0 without a splice).
    """
    joints = np.asarray(joints, dtype=np.float64).copy()
    if d <= 0 or d >= len(joints) or d > len(prefix):
        return joints, 0.0
    last = np.asarray(prefix[d - 1][:7], dtype=np.float64)
    step = joints[d] - last
    excess = float(np.max(np.abs(step)))
    if excess <= limit:
        return joints, excess
    offset = last + np.clip(step, -limit, limit) - joints[d]
    n = max(1, math.ceil(float(np.max(np.abs(offset))) / limit - 1e-9))
    for k in range(min(n, len(joints) - d)):
        joints[d + k] += offset * (1.0 - k / n)
    return joints, excess


def _wrapper_class():
    """Build the `SynthManipMolmoInferenceWrapper` subclass once `olmo` is importable."""
    shims.install()
    import torch
    from olmo.models.molmobot.inference_wrapper import SynthManipMolmoInferenceWrapper
    from olmo.models.model_config import BaseModelConfig
    from safetensors.torch import load_file

    class ShardedWrapper(SynthManipMolmoInferenceWrapper):
        """Loads bf16 safetensors shards one at a time onto the model's device."""

        def _load_checkpoint(self) -> None:
            ckpt = Path(self.checkpoint_path)
            self.model_config = BaseModelConfig.load(str(ckpt / 'config.yaml'), key='model')
            cfg = self.model_config
            self.max_seq_len = cfg.llm.max_sequence_length
            self.action_horizon = getattr(cfg, 'action_horizon', 16)
            self.action_dim = getattr(cfg, 'action_dim', 7)
            self.n_obs_steps = getattr(cfg, 'n_obs_steps', 1)
            if self.num_flow_steps is None:
                self.num_flow_steps = getattr(cfg, 'flow_matching_num_steps', 10)
            if self.states_mode is not None:
                cfg.states_mode = self.states_mode
            # The config names the tokenizer by its HF repo; an offline image points this at a local copy.
            tokenizer_dir = os.environ.get('MOLMOBOT_TOKENIZER')
            if tokenizer_dir:
                cfg.llm.tokenizer.identifier = tokenizer_dir

            t0 = time.monotonic()
            with torch.device('meta'):
                model = cfg.build_model()
            model.to(torch.bfloat16)
            model.to_empty(device=self.device)

            index = json.loads((ckpt / INDEX).read_text())
            expected = set(model.state_dict().keys())
            loaded: set[str] = set()
            device = str(self.device)
            for shard in sorted(set(index['weight_map'].values())):
                tensors = load_file(str(ckpt / shard), device=device)
                missing_unexpected = model.load_state_dict(tensors, strict=False, assign=False)
                if missing_unexpected.unexpected_keys:
                    raise RuntimeError(f'{shard}: unexpected keys {missing_unexpected.unexpected_keys[:5]}')
                loaded.update(tensors.keys())
                del tensors
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
            if loaded != expected:
                raise RuntimeError(f'checkpoint did not cover the model: missing {sorted(expected - loaded)[:5]}')

            # Same as upstream: its `load_state_dict(strict=True)` covers every tensor, so nothing else to init.
            model.to(self.device, dtype=torch.bfloat16)
            self.model = model.eval()
            log.info(f'MolmoBot loaded {len(loaded)} tensors in {time.monotonic() - t0:.1f}s on {self.device}')

    return ShardedWrapper


class _Session:
    __slots__ = ('prev_exo', 'prev_wrist', 'calls', 'prev_chunk', 'inpainted', 'free', 'clipped', 'max_excess',
                 'shift_sum', 'shifted', 'state_swapped', 'max_state_shift', 'ticks_in', 'ticks_out', 'capped',
                 'speed', 'stall', 'nohist_left', 'kicks', 'triggers', 'extra_calls', 'first_pose', 'first_state')

    def __init__(self):
        self.prev_exo: np.ndarray | None = None
        self.prev_wrist: np.ndarray | None = None
        self.calls = 0
        self.prev_chunk: np.ndarray | None = None  # last returned `(T, 8)` actions, for `inpaint='aligned'`
        self.inpainted = 0  # calls sampled with a pinned prefix
        self.free = 0  # calls sampled without one (a session's first, no context, d = 0, or a fallback)
        self.clipped = 0  # splices the splice guard ramped (pre-guard step over the limit)
        self.max_excess = 0.0  # largest pre-guard splice step, rad
        self.shift_sum = 0.0  # sum of the prefix shifts (ticks) of the calls `inpaint_align='offset'` resampled
        self.shifted = 0  # calls `inpaint_align='offset'` resampled
        self.state_swapped = 0  # calls whose model state `state_from='prefix_tail'` replaced
        self.max_state_shift = 0.0  # largest max|prefix tail - observed joints| of those calls, rad
        self.ticks_in = 0  # actions before `play_speed` resampling
        self.ticks_out = 0  # actions after it
        self.capped = 0  # resampled ticks the per-tick step cap slowed below `play_speed`
        self.speed: float | None = None  # this session's play speed, fixed on its first call (`session_speed`)
        self.stall: stall_mod.StallDetector | None = None  # `stall_kick` detector, None when off
        self.nohist_left = 0  # calls still to run without the history frame (`stall_kick='nohist'`)
        self.kicks = 0  # stall kicks applied
        self.triggers = 0  # stall triggers (kicked or not)
        self.extra_calls = 0  # extra policy calls the kicks made
        self.first_pose: np.ndarray | None = None  # last row of the session's first chunk (`stall_kick='nudge'`)
        self.first_state: np.ndarray | None = None  # observed joints at the session's first call


INPAINT_MODES = (None, 'rtc', 'aligned')
INPAINT_ALIGNS = ('index', 'offset')
STATE_SOURCES = ('observed', 'prefix_tail')


class MolmoBotModel(Model):
    """MolmoBot-DROID behind Positronic's offboard `Model` interface."""

    def __init__(
        self,
        checkpoint_dir: str,
        *,
        device: str = 'cuda',
        num_flow_steps: int | None = None,
        execute_steps: int = 8,
        max_joint_delta: float | None = 0.2,
        seed: int | None = None,
        use_history: bool = True,
        compile_head: str | None = None,
        inpaint: str | None = None,
        inpaint_lead_steps: int = 0,
        inpaint_tau: float = 2.0,
        inpaint_soft: int = 4,
        splice_guard: float | None = None,
        inpaint_align: str = 'index',
        state_from: str = 'observed',
        play_speed: float = 1.0,
        play_max_step: float | None = FRANKA_MAX_STEP,
        play_speed_pick: float | None = None,
        play_speed_open: float | None = None,
        zero_noise: bool = False,
        stall_kick: str = 'off',
        stall_n: int = 3,
        stall_eps_cmd: float = 0.02,
        stall_eps_state: float = 0.02,
        stall_use_cmd: bool = True,
        stall_use_state: bool = True,
        stall_nohist_calls: int = 2,
        stall_noise_scale: float = 1.5,
        stall_noise_tries: int = 3,
        stall_max_kicks: int = 3,
        stall_nudge_rad: float = 0.05,
        stall_nudge_step: float = 0.05,
        stall_log_calls: bool = False,
        agent: Any = None,
    ):
        """`agent` replaces the MolmoBot wrapper, for tests; it needs `get_action_chunk` and `n_obs_steps`.

        `inpaint` pins the start of each new chunk to the actions the robot plays while it is computed (see
        `roboperst.molmobot.inpaint`):

        - `'rtc'`: with `schedule='rtc'`, the prefix is the request's `action_prefix` and the pinned length is
          `ceil(estimated_latency_sec * 15)`, with `inpaint_soft` decaying steps (`inpaint_tau`) after it;
        - `'aligned'`: with `schedule='aligned'` and `lead_skip_steps=k`, the prefix is the last `k` actions of the
          session's previous answer (`inpaint_lead_steps=k`), the ones that play during the lead.

        Calls without a prefix (a session's first, or no context) sample as before.

        `splice_guard=limit` (needs `inpaint`; 0.1 recommended): ramp the first played action of each new chunk in
        from the last commanded action before the splice (the same prefix and `d` as the inpainting), at most `limit`
        rad per joint and tick (see `guard_splice`). It applies whether or not that call's inpainting succeeded, and
        `session.prev_chunk` holds the guarded output. None (default) leaves the output as before.

        `inpaint_align` (with `inpaint='rtc'`): `'index'` (default) pins row `i` to `action_prefix[i]`. `'offset'`
        pins row `i` to the prefix at position `i + shift`, `shift = -observation_offset_sec * 15` (interpolated, see
        `inpaint.align_prefix`): the prefix starts at the action playing at call time, up to a tick before the call,
        while the new chunk's row `i` is due `i` ticks after the call, so `'index'` plays the pinned actions up to a
        tick late (a hold or step back on arrival, then a jump at the first free row). `d` and the guard's anchor
        `prefix[d - 1]` are then counted on the new chunk's timeline.

        `state_from='prefix_tail'` (needs `inpaint`): when the call has a splice, the model's joint state is the last
        committed action `prefix[d - 1][:7]` (the arm's target when the new chunk starts playing) instead of the
        observed joints; the gripper state stays observed. The step limiter still measures step 0 against the
        observed joints. `'observed'` (default) is as before.

        `play_speed=f` (> 1; not with `inpaint`): resample each returned chunk to play `f` times faster along the
        same path, `ceil(T / f)` ticks, each tick's joint step capped at `play_max_step` (Franka 2.175 rad/s at
        15 Hz) by slowing that tick, never below 1x (see `speed_up`). Applied after the step limiter. 1 (default)
        is as before.

        `play_speed_pick=f` (>= 1; not with `inpaint`): sessions whose first prompt is a pure pick (`is_pure_pick`:
        "pick up the X." with no place / put / on / in clause) play at `f` instead of `play_speed`; every other
        session plays at `play_speed`. The speed is fixed per session on its first call. None (default) is as
        before: every session plays at `play_speed`.

        `play_speed_open=f` (>= 1; not with `inpaint`): the same for sessions whose first prompt starts with "open"
        (`is_open_prompt`); 1.0 plays them unchanged while the others play at `play_speed`. A prompt is never both a
        pure pick and an open. None (default) is as before.

        `zero_noise=True`: start every flow sample from zeros instead of Gaussian noise (the patched sampler in
        `roboperst.molmobot.inpaint`, which equals upstream otherwise), so a chunk depends only on the observation and
        prompt. False (default) is as before: noise drawn from the per-session, per-call seeded generator.

        `stall_kick` (not with `inpaint`; docs/stage-src-stallkick-20261109.md): per session, a `stall.StallDetector`
        (`stall_n` calls, `stall_eps_cmd` / `stall_eps_state` rad, `stall_use_cmd` / `stall_use_state`) flags a call
        that ends a run of static calls; at most `stall_max_kicks` kicks per session, then triggers are only logged.

        - `'off'` (default): no detector; behaviour as before.
        - `'detect'`: detect and log only (calibration); the chunks are unchanged.
        - `'nohist'`: re-sample the triggering call without the history frame, and run the next
          `stall_nohist_calls - 1` calls without it too, then restore history.
        - `'noise'`: re-sample the triggering call from fresh noise scaled by `stall_noise_scale` until the chunk's
          range reaches `stall_eps_cmd` (at most `stall_noise_tries` samples; the widest is kept).
        - `'nudge'`: prepend a move of `stall_nudge_rad` (largest joint; ramped at `stall_nudge_step` per tick)
          toward the session's first commanded pose (or along the first chunk's motion when the arm is there) and
          play the static chunk shifted by it.

        `stall_log_calls=True` also logs every call's detector record (cmd range, joint delta, grip).
        """
        if inpaint not in INPAINT_MODES:
            raise ValueError(f'inpaint must be one of {INPAINT_MODES}, got {inpaint!r}')
        if inpaint == 'aligned' and inpaint_lead_steps <= 0:
            raise ValueError('inpaint=aligned needs inpaint_lead_steps > 0 (the router lead_skip_steps)')
        if splice_guard is not None and (inpaint is None or not splice_guard > 0):
            raise ValueError(f'splice_guard needs inpaint set and a positive delta, got {splice_guard!r}')
        if inpaint_align not in INPAINT_ALIGNS:
            raise ValueError(f'inpaint_align must be one of {INPAINT_ALIGNS}, got {inpaint_align!r}')
        if inpaint_align == 'offset' and inpaint != 'rtc':
            raise ValueError('inpaint_align=offset needs inpaint=rtc')
        if state_from not in STATE_SOURCES:
            raise ValueError(f'state_from must be one of {STATE_SOURCES}, got {state_from!r}')
        if state_from == 'prefix_tail' and inpaint is None:
            raise ValueError('state_from=prefix_tail needs inpaint set')
        if not play_speed >= 1.0:
            raise ValueError(f'play_speed must be >= 1, got {play_speed!r}')
        if play_speed != 1.0 and inpaint is not None:
            raise ValueError('play_speed != 1 is not supported with inpaint (the prefix timing assumes 1x)')
        if play_speed_pick is not None and not play_speed_pick >= 1.0:
            raise ValueError(f'play_speed_pick must be >= 1 or None, got {play_speed_pick!r}')
        if play_speed_pick not in (None, 1.0) and inpaint is not None:
            raise ValueError('play_speed_pick != 1 is not supported with inpaint (the prefix timing assumes 1x)')
        if play_speed_open is not None and not play_speed_open >= 1.0:
            raise ValueError(f'play_speed_open must be >= 1 or None, got {play_speed_open!r}')
        if play_speed_open not in (None, 1.0) and inpaint is not None:
            raise ValueError('play_speed_open != 1 is not supported with inpaint (the prefix timing assumes 1x)')
        if play_max_step is not None and not play_max_step > 0:
            raise ValueError(f'play_max_step must be positive or None, got {play_max_step!r}')
        if stall_kick not in stall_mod.STALL_KICKS:
            raise ValueError(f'stall_kick must be one of {stall_mod.STALL_KICKS}, got {stall_kick!r}')
        if stall_kick != 'off':
            if inpaint is not None:
                raise ValueError('stall_kick is not supported with inpaint')
            stall_mod.StallDetector(stall_n, stall_eps_cmd, stall_eps_state, stall_use_cmd, stall_use_state)  # checks
            if stall_max_kicks < 0:
                raise ValueError(f'stall_max_kicks must be >= 0, got {stall_max_kicks!r}')
        if stall_kick == 'nohist' and stall_nohist_calls < 1:
            raise ValueError(f'stall_nohist_calls must be >= 1, got {stall_nohist_calls!r}')
        if stall_kick == 'noise':
            if zero_noise:
                raise ValueError('stall_kick=noise needs Gaussian noise, not zero_noise')
            if not (stall_noise_scale > 0 and stall_noise_tries >= 1):
                raise ValueError(f'stall_noise_scale must be > 0 and stall_noise_tries >= 1, got '
                                 f'{stall_noise_scale!r}, {stall_noise_tries!r}')
        if stall_kick == 'nudge' and not (0 < stall_nudge_rad <= 0.1 and 0 < stall_nudge_step <= FRANKA_MAX_STEP):
            raise ValueError(f'stall_nudge_rad must be in (0, 0.1] and stall_nudge_step in (0, {FRANKA_MAX_STEP:.3f}], '
                             f'got {stall_nudge_rad!r}, {stall_nudge_step!r}')
        if agent is None:
            import torch

            if device.startswith('cuda') and not torch.cuda.is_available():
                raise RuntimeError('MolmoBot found no CUDA GPU; pass --model.device=cpu to run on the CPU')
            agent = _wrapper_class()(checkpoint_path=checkpoint_dir, device=device, num_flow_steps=num_flow_steps)
            if compile_head:
                # Compiles only the DiT head (the flow-matching loop body); the backbone stays eager.
                # 'inductor' is torch.compile's default mode; 'reduce-overhead' adds CUDA graphs.
                mode = None if compile_head == 'inductor' else compile_head
                agent.model.action_expert = torch.compile(agent.model.action_expert, mode=mode)
        self._agent = agent
        self._inpaint = inpaint
        self._inpaint_lead = int(inpaint_lead_steps)
        self._inpaint_tau = float(inpaint_tau)
        self._inpaint_soft = int(inpaint_soft)
        self._splice_guard = None if splice_guard is None else float(splice_guard)
        self._inpaint_align = inpaint_align
        self._state_from = state_from
        self._play_speed = float(play_speed)
        self._play_max_step = None if play_max_step is None else float(play_max_step)
        self._play_speed_pick = None if play_speed_pick is None else float(play_speed_pick)
        self._play_speed_open = None if play_speed_open is None else float(play_speed_open)
        self._inpaint_logged = False
        self._inpaint_calls = 0
        self._inpaint_failed = False
        # The flow module whose sampler reads the per-call prefix: the real model, or a test agent itself.
        self._flow = getattr(agent, 'model', None) if hasattr(getattr(agent, 'model', None), 'action_expert') else agent
        if (inpaint or zero_noise) and self._flow is not agent:
            rtc_inpaint.install(self._flow)
            self._flow.rtc_zero_noise = bool(zero_noise)
        if stall_kick == 'noise':
            # The patched sampler (equal to upstream at scale 1) scales the initial noise by `rtc_noise_scale`.
            if self._flow is not agent and not hasattr(self._flow, 'rtc_noise_scale'):
                rtc_inpaint.install(self._flow)
            self._flow.rtc_noise_scale = 1.0
        self._stall_kick = stall_kick
        self._stall_args = (int(stall_n), float(stall_eps_cmd), float(stall_eps_state), bool(stall_use_cmd),
                            bool(stall_use_state))
        self._stall_nohist_calls = int(stall_nohist_calls)
        self._stall_noise_scale = float(stall_noise_scale)
        self._stall_noise_tries = int(stall_noise_tries)
        self._stall_max_kicks = int(stall_max_kicks)
        self._stall_nudge = (float(stall_nudge_rad), float(stall_nudge_step))
        self._stall_log_calls = bool(stall_log_calls)
        self._stall_failed = False
        self._execute_steps = execute_steps
        self._max_joint_delta = max_joint_delta
        self._seed = seed
        self._use_history = use_history and getattr(agent, 'n_obs_steps', 1) > 1
        if stall_kick == 'nohist' and not self._use_history:
            raise ValueError('stall_kick=nohist needs the history frame (use_history and n_obs_steps > 1)')
        self._sessions: dict[str, _Session] = {}
        name = Path(checkpoint_dir).name
        self._meta = {
            'type': 'molmobot',
            'checkpoint_id': name,
            'model_id': name,
            'execute_steps': execute_steps,
            'max_joint_delta': max_joint_delta,
            'num_flow_steps': getattr(agent, 'num_flow_steps', num_flow_steps),
            'use_history': self._use_history,
            'compile_head': compile_head,
            **({'zero_noise': True} if zero_noise else {}),
            **({'inpaint': inpaint, 'inpaint_tau': inpaint_tau, 'inpaint_soft': inpaint_soft} if inpaint else {}),
            **({'inpaint_lead_steps': self._inpaint_lead} if inpaint == 'aligned' else {}),
            **({'splice_guard': self._splice_guard} if self._splice_guard is not None else {}),
            **({'inpaint_align': inpaint_align} if inpaint_align != 'index' else {}),
            **({'state_from': state_from} if state_from != 'observed' else {}),
            **({'play_speed': self._play_speed, 'play_max_step': self._play_max_step}
               if self._play_speed != 1.0 or self._play_speed_pick is not None or self._play_speed_open is not None
               else {}),
            **({'play_speed_pick': self._play_speed_pick} if self._play_speed_pick is not None else {}),
            **({'play_speed_open': self._play_speed_open} if self._play_speed_open is not None else {}),
            **({'stall_kick': stall_kick, 'stall_n': int(stall_n), 'stall_eps_cmd': float(stall_eps_cmd),
                'stall_eps_state': float(stall_eps_state), 'stall_use_cmd': bool(stall_use_cmd),
                'stall_use_state': bool(stall_use_state), 'stall_max_kicks': int(stall_max_kicks),
                **({'stall_nohist_calls': int(stall_nohist_calls)} if stall_kick == 'nohist' else {}),
                **({'stall_noise_scale': float(stall_noise_scale), 'stall_noise_tries': int(stall_noise_tries)}
                   if stall_kick == 'noise' else {}),
                **({'stall_nudge_rad': float(stall_nudge_rad), 'stall_nudge_step': float(stall_nudge_step)}
                   if stall_kick == 'nudge' else {})}
               if stall_kick != 'off' else {}),
        }

    def _generator(self, session: _Session):
        if self._seed is None:
            return None
        import torch

        device = getattr(self._agent, 'device', 'cpu')
        gen = torch.Generator(device=device)
        gen.manual_seed(self._seed * 1_000_003 + session.calls)
        return gen

    def session_speed(self, task: str) -> float:
        """Play speed of a session whose first prompt is `task`: `play_speed_pick` for a pure pick,
        `play_speed_open` for an open prompt (when set), else `play_speed`."""
        if self._play_speed_pick is not None and is_pure_pick(task):
            return self._play_speed_pick
        if self._play_speed_open is not None and is_open_prompt(task):
            return self._play_speed_open
        return self._play_speed

    def images_for(self, session: _Session, exo: np.ndarray, wrist: np.ndarray) -> list[np.ndarray]:
        if self._use_history and session.prev_exo is not None:
            return [session.prev_exo, exo, session.prev_wrist, wrist]
        return [exo, wrist]

    def __call__(self, obs: dict[str, Any], *, session_id: str) -> list[dict[str, Any]]:
        session = self._sessions.setdefault(session_id, _Session())
        if session.speed is None:
            session.speed = self.session_speed(str(obs.get(mb.TASK, '')))
        exo = np.ascontiguousarray(obs[mb.EXO_IMAGE], dtype=np.uint8)
        wrist = np.ascontiguousarray(obs[mb.WRIST_IMAGE], dtype=np.uint8)
        state = np.asarray(obs[mb.STATE], dtype=np.float32).reshape(-1)
        images = self.images_for(session, exo, wrist)
        if session.nohist_left > 0:  # `stall_kick='nohist'`: this call runs without the history frame
            session.nohist_left -= 1
            images = [exo, wrist]

        splice = plan = None
        if self._inpaint:
            try:
                splice = self._splice_point(obs, session)
                plan = None if splice is None else self._inpaint_plan(*splice)
            except Exception:  # never fail an episode over the prefix: fall back to the naive splice
                if not self._inpaint_failed:
                    self._inpaint_failed = True
                    log.exception(f'inpaint {self._inpaint}: planning failed; sampling free (logged once)')
        model_state = state
        if self._state_from == 'prefix_tail' and splice is not None:
            model_state = state.copy()
            model_state[:7] = np.asarray(splice[0][splice[1] - 1][:7], dtype=np.float32)
            session.state_swapped += 1
            session.max_state_shift = max(session.max_state_shift,
                                          float(np.max(np.abs(model_state[:7] - state[:7]))))
        chunk = None
        if plan is not None:
            self._flow.rtc_inpaint = plan
            try:
                chunk = self._agent.get_action_chunk(
                    images=images, task_description=obs.get(mb.TASK, ''), state=model_state,
                    generator=self._generator(session),
                )
            except Exception:  # the patched sampler failed: retry this call free rather than fail the episode
                if not self._inpaint_failed:
                    self._inpaint_failed = True
                    log.exception(f'inpaint {self._inpaint}: inpainted sampling failed; retrying free (logged once)')
            finally:
                self._flow.rtc_inpaint = None
        if chunk is None:
            chunk = self._agent.get_action_chunk(
                images=images, task_description=obs.get(mb.TASK, ''), state=model_state,
                generator=self._generator(session),
            )
            session.free += 1
        else:
            session.inpainted += 1
        session.prev_exo, session.prev_wrist = exo, wrist
        session.calls += 1

        joints, grip = self._chunk_joints(chunk, state)
        if self._stall_kick != 'off':
            joints, grip = self._stall_step(session, session_id, obs, images, model_state, state, joints, grip)
        if self._splice_guard is not None and splice is not None:
            joints, excess = guard_splice(joints, splice[0], splice[1], self._splice_guard)
            session.max_excess = max(session.max_excess, excess)
            if excess > self._splice_guard:
                session.clipped += 1
        if session.speed != 1.0:
            session.ticks_in += len(joints)
            joints, grip, capped = speed_up(joints, grip, state[:7], session.speed, self._play_max_step)
            session.ticks_out += len(joints)
            session.capped += capped
        actions = np.concatenate([joints, grip[:, None]], axis=1)
        session.prev_chunk = actions
        return [{ACTION: actions[t]} for t in range(len(actions))]

    def _chunk_joints(self, chunk, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`(joints (T, 7), grip (T,))` of a raw chunk: the first `execute_steps` rows, step-limited and clamped."""
        chunk = np.asarray(chunk, dtype=np.float64)[: self._execute_steps]
        return limit_joint_steps(chunk[:, :7], state[:7], self._max_joint_delta), clamp_gripper(chunk[:, 7])

    def _kick_generator(self, session: _Session, attempt: int):
        """A fresh generator for a `stall_kick='noise'` re-sample; None without a seed (the global RNG has moved on)."""
        if self._seed is None:
            return None
        import torch

        gen = torch.Generator(device=getattr(self._agent, 'device', 'cpu'))
        gen.manual_seed(self._seed * 1_000_003 + session.calls + 7_777_777 * (attempt + 1))
        return gen

    def _resample(self, images, obs, model_state, state, generator) -> tuple[np.ndarray, np.ndarray]:
        chunk = self._agent.get_action_chunk(images=images, task_description=obs.get(mb.TASK, ''), state=model_state,
                                             generator=generator)
        return self._chunk_joints(chunk, state)

    def _stall_step(self, session: _Session, session_id: str, obs, images, model_state, state, joints, grip):
        """Run this call through the session's stall detector and apply the kick on a trigger (`stall_kick`)."""
        call = session.calls - 1
        if session.stall is None:
            session.stall = stall_mod.StallDetector(*self._stall_args)
        if call == 0:
            session.first_pose = np.asarray(joints[-1][:7], dtype=np.float64).copy() if len(joints) else None
            session.first_state = np.asarray(state[:7], dtype=np.float64).copy()
        observed_grip = float(state[7]) / GRIPPER_QPOS_CLOSED if len(state) > 7 else 0.0
        closed = bool(len(grip) and grip[-1] >= 1.0) or observed_grip >= 0.5
        window = session.stall.observe(call, joints, grip, state[:7], closed)
        if self._stall_log_calls:
            r = session.stall.window[-1]
            log.info(f'stall rec: session {session_id} call {call} cmd={r.cmd:.4f} '
                     f'dq={"-" if r.state_delta is None else f"{r.state_delta:.4f}"} grip={r.grip} closed={int(closed)}')
        if window is None:
            return joints, grip
        session.triggers += 1
        session.stall.reset()
        info = stall_mod.fmt_window(window)
        mode = self._stall_kick
        if mode == 'detect' or session.kicks >= self._stall_max_kicks:
            log.info(f'stall {mode}: session {session_id} call {call} trigger {session.triggers} {info} -> no kick'
                     + (f' (cap {self._stall_max_kicks})' if mode != 'detect' else ''))
            return joints, grip
        session.kicks += 1
        detail = ''
        try:
            if mode == 'nohist':
                new = self._resample([images[1], images[3]] if len(images) == 4 else images, obs, model_state, state,
                                     self._generator(session))
                session.extra_calls += 1
                session.nohist_left = self._stall_nohist_calls - 1
                detail = f'nohist_calls={self._stall_nohist_calls}'
            elif mode == 'noise':
                best, tries = None, 0
                eps = self._stall_args[1]
                for attempt in range(self._stall_noise_tries):
                    self._flow.rtc_noise_scale = self._stall_noise_scale
                    try:
                        cand = self._resample(images, obs, model_state, state, self._kick_generator(session, attempt))
                    finally:
                        self._flow.rtc_noise_scale = 1.0
                    session.extra_calls += 1
                    tries += 1
                    if best is None or stall_mod.chunk_range(cand[0]) > stall_mod.chunk_range(best[0]):
                        best = cand
                    if stall_mod.chunk_range(cand[0]) >= eps:
                        break
                new = best
                detail = f'tries={tries} scale={self._stall_noise_scale:g}'
            else:  # nudge
                target = session.first_pose if session.first_pose is not None else state[:7]
                direction = np.asarray(target, dtype=np.float64) - np.asarray(state[:7], dtype=np.float64)
                if float(np.max(np.abs(direction))) <= 1e-3 and session.first_state is not None:
                    direction = np.asarray(target, dtype=np.float64) - session.first_state
                new = stall_mod.nudge_joints(joints, grip, state[:7], direction, *self._stall_nudge)
                detail = 'nudge skipped (no direction)' if new is None else f'nudge={self._stall_nudge[0]:g}'
                if new is None:
                    new = (joints, grip)
        except Exception:  # never fail an episode over a kick: keep the original chunk
            if not self._stall_failed:
                self._stall_failed = True
                log.exception(f'stall {mode}: kick failed; keeping the chunk (logged once)')
            return joints, grip
        log.info(f'stall {mode}: session {session_id} call {call} kick {session.kicks}/{self._stall_max_kicks} '
                 f'{info} -> cmd={stall_mod.chunk_range(new[0]):.4f} {detail}')
        return new

    def _horizon(self) -> int:
        config = getattr(self._flow, 'config', None)
        return int(getattr(config, 'action_horizon', None) or getattr(self._agent, 'action_horizon', 16))

    def _splice_point(self, obs: dict[str, Any], session: _Session) -> tuple[np.ndarray, int] | None:
        """`(prefix (n, 8) in robot space, d)` for this call, or None without a prefix.

        The prefix is what the robot plays while this call runs; `d` is the index of the new chunk's first played
        action, so `prefix[:d]` is committed and `prefix[d - 1]` is the last command before the splice.
        """
        horizon = self._horizon()
        if self._inpaint == 'rtc':
            raw = obs.get(mb.PREFIX)
            if not self._inpaint_logged and raw is not None:
                self._inpaint_logged = True
                log.info(f'inpaint rtc: action_prefix {rtc_inpaint.describe(raw)}; '
                         f'estimated_latency_sec={obs.get(mb.LATENCY)}')
            prefix = rtc_inpaint.parse_prefix(raw)
            if prefix is None:
                if raw is not None and (raw.get('actions') if isinstance(raw, dict) else raw):
                    log.warning(f'inpaint rtc: unusable action_prefix {rtc_inpaint.describe(raw)}; sampling free')
                return None
            if self._inpaint_align == 'offset':
                shift = rtc_inpaint.prefix_shift(raw)
                prefix = rtc_inpaint.align_prefix(prefix, shift)
                if prefix is None:
                    return None
                session.shift_sum += shift
                session.shifted += 1
            d = rtc_inpaint.committed_steps(obs.get(mb.LATENCY), len(prefix), horizon)
        else:
            if session.prev_chunk is None:
                return None
            # The previous answer was skipped by the router unless it was the session's first call.
            prefix = rtc_inpaint.lead_tail(session.prev_chunk, self._inpaint_lead, skipped=session.calls > 1)
            d = min(self._inpaint_lead, horizon)
        if d <= 0:
            return None
        return prefix, d

    def _inpaint_plan(self, prefix: np.ndarray, d: int) -> tuple[np.ndarray, np.ndarray]:
        """`(normalized prefix (H, A), weights (H,))` that pin the first `d` steps of this call's chunk."""
        horizon = self._horizon()
        norm = rtc_inpaint.normalize_prefix(self._agent, prefix)
        weights = rtc_inpaint.prefix_weights(horizon, d, len(prefix), self._inpaint_tau, self._inpaint_soft)
        self._inpaint_calls += 1
        if self._inpaint_calls <= 3 or self._inpaint_calls % 500 == 0:
            log.info(f'inpaint {self._inpaint}: call {self._inpaint_calls} d={d} prefix={len(prefix)} '
                     f'soft={int(((weights > 0) & (weights < 1)).sum())}')
        return rtc_inpaint.padded_prefix(norm, horizon), weights

    def end_session(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session is not None and self._stall_kick != 'off':
            log.info(f'stall {self._stall_kick}: session {session_id} calls={session.calls} '
                     f'triggers={session.triggers} kicks={session.kicks} extra_calls={session.extra_calls}')
        if session is not None and session.speed not in (None, 1.0):
            log.info(f'play_speed {session.speed}: session {session_id} calls={session.calls} '
                     f'ticks_in={session.ticks_in} ticks_out={session.ticks_out} capped={session.capped}')
        if self._inpaint and session is not None:
            log.info(f'inpaint {self._inpaint}: session {session_id} calls={session.calls} '
                     f'inpainted={session.inpainted} free={session.free}'
                     + (f' clipped={session.clipped} max_excess={session.max_excess:.3f}'
                        if self._splice_guard is not None else '')
                     + (f' shifted={session.shifted} mean_shift={session.shift_sum / max(session.shifted, 1):.3f}'
                        if self._inpaint_align == 'offset' else '')
                     + (f' state_swapped={session.state_swapped} max_state_shift={session.max_state_shift:.3f}'
                        if self._state_from == 'prefix_tail' else ''))

    def meta(self) -> dict[str, Any]:
        return dict(self._meta)

    def close(self) -> None:
        self._sessions.clear()
        if getattr(self._agent, 'model', None) is not None:
            self._agent.model = None
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass


def generic_warm_prompts(max_extra_words: int = 32) -> list[str]:
    """Prompts whose token counts form a contiguous run from a one-word instruction up, one extra word each.

    With a compiled head every distinct sequence length is its own CUDA graph; warming this run covers any
    instruction whose length falls inside it, whatever its words. The 320 board instructions span 19 tokens
    (423..441 with 2 images); this run starts below them and ends about a dozen tokens above.
    """
    return [' '.join(['pick'] + ['red'] * k) + '.' for k in range(max_extra_words + 1)]


def warm_shapes(policy: 'MolmoBotModel', prompts: list[str], *, calls_per_shape: int = 2) -> dict[str, Any]:
    """Run inference once per distinct (image count, sequence length) the prompts produce, before serving.

    The sequence length is the prompt tokens plus image tokens: 2 images on an episode's first call, 4 with
    history. Each distinct length is found by running the preprocessor alone (CPU, cheap); one prompt per length
    then goes through the full model `calls_per_shape` times (CUDA graph trees record on the second call).
    Returns timings and the shapes warmed.
    """
    agent = policy._agent
    obs = warm_observation()
    exo, wrist, state = obs[mb.EXO_IMAGE], obs[mb.WRIST_IMAGE], obs[mb.STATE]
    t0 = time.monotonic()
    image_sets = {2: [exo, wrist]}
    if policy._use_history:
        image_sets[4] = [exo, exo, wrist, wrist]
    norm_state = agent._prepare_state(state)
    shapes: dict[tuple[int, int], str] = {}
    for n, images in image_sets.items():
        for prompt in dict.fromkeys(prompts):
            example = {'style': 'demo', 'question': prompt, 'image': images, 'state': norm_state}
            shapes.setdefault((n, len(agent.preprocessor(example)['input_tokens'])), prompt)
    t_scan = time.monotonic() - t0
    slowest = 0.0
    for (n, _), prompt in sorted(shapes.items()):
        for _ in range(calls_per_shape):
            t = time.monotonic()
            agent.get_action_chunk(images=image_sets[n], task_description=prompt, state=state)
            slowest = max(slowest, time.monotonic() - t)
    total = time.monotonic() - t0
    lengths = {n: sorted(L for m, L in shapes if m == n) for n in image_sets}
    log.info(f'warmed {len(shapes)} shapes in {total:.1f}s (scan {t_scan:.1f}s, slowest call {slowest:.2f}s): '
             + ', '.join(f'{n} images lengths {v[0]}..{v[-1]} ({len(v)})' for n, v in lengths.items()))
    return {'shapes': len(shapes), 'seconds': total, 'scan_seconds': t_scan, 'slowest_call_s': slowest,
            'lengths': {str(n): v for n, v in lengths.items()}}


def load_warm_tasks(path: str | os.PathLike | None) -> list[str]:
    """Task strings from a JSON file: a list of strings, or `{"episodes": [{"task": ...}]}`; empty for no path."""
    if not path:
        return []
    data = json.loads(Path(path).read_text())
    items = data['episodes'] if isinstance(data, dict) else data
    return [e['task'] if isinstance(e, dict) else str(e) for e in items]


def warm_compiled_head(policy: 'MolmoBotModel', warm_tasks: str | os.PathLike | None) -> dict[str, Any]:
    """With a compiled head, warm every sequence length the generic prompt sweep and the given tasks produce,
    so no CUDA graph is recorded inside an episode."""
    return warm_shapes(policy, generic_warm_prompts() + load_warm_tasks(warm_tasks))


def warm_observation(task: str = 'pick up the object') -> dict[str, Any]:
    return {
        mb.EXO_IMAGE: np.zeros(WARM_IMAGE_SHAPE, dtype=np.uint8),
        mb.WRIST_IMAGE: np.zeros(WARM_IMAGE_SHAPE, dtype=np.uint8),
        mb.STATE: np.array([0, -0.4, 0, -2.4, 0, 2.0, 0.8, 0], dtype=np.float32),
        mb.TASK: task,
    }
