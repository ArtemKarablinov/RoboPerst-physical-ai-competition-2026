"""Prefix inpainting for MolmoBot's flow-matching sampler (the real-time chunking method of Black et al., 2025).

With a real-time schedule the robot keeps playing the previous chunk while the next one is computed. The actions
that play during the expected latency are committed: whatever the new chunk says for those steps never reaches
the robot. A naive splice samples the new chunk unconditioned and plays it from the step due when the answer lands,
so the new chunk's first played action can jump away from where the old chunk left the arm. Inpainting samples the
new chunk with its first `d` actions pinned to the committed prefix, so the DiT generates a continuation of it.

Flow convention (`olmo/models/molmobot/molmobot.py`): `x_t = (1 - t) * x0 + t * x1`, with t from 0 (noise x0)
to 1 (data x1), and Euler steps `x += dt * v(x, t)`. Before each velocity call the sampler replaces the prefix part
of the trajectory with the point the prefix would have at that t on the same noise, `(1 - t) * x0 + t * p`, blended
by a per-step weight `w`:

- `w = 1` for the committed steps `i < d`;
- `w = exp(-(i - d + 1) / tau)` for `soft` steps after them, where the prefix is known (soft guidance);
- `w = 0` after that.

After the last Euler step the same blend is applied with t = 1, so the committed steps equal the prefix exactly.

The prefix is in the robot's action space (7 absolute joints, grip in {0, 1}); `normalize_prefix` maps it into
the model's normalized action space with the inverse of the checkpoint's output unnormalizer.
"""

import logging
import math
from typing import Any, Callable

import numpy as np

log = logging.getLogger(__name__)

FPS = 15.0
ROBOTIQ_CLOSED = 255.0


def committed_steps(latency_sec: float | None, n_prefix: int, horizon: int, fps: float = FPS) -> int:
    """d = ceil(latency * fps), capped by the prefix length and the horizon; 0 without a latency estimate."""
    if latency_sec is None or not latency_sec > 0 or n_prefix <= 0:
        return 0
    return int(min(math.ceil(latency_sec * fps - 1e-9), n_prefix, horizon))


def prefix_shift(prefix: Any, fps: float = FPS) -> float:
    """`-observation_offset_sec * fps` of an RTC `action_prefix` context: how many ticks `actions[0]` leads the call.

    Positronic 0.4.3 `RTCSchedule.prefix(now)` sends the actions from the one playing at `now`, with
    `observation_offset_sec = (due(actions[0]) - now)` in `(-1 / fps, 0]`, so `actions[j]` is due at
    `now + offset + j / fps`, while the new chunk's row `i` is due at `now + i / fps` (later chunks start at the call
    time). Row `i` of the new chunk therefore sits at prefix position `i + shift`. 0 without the field.
    """
    if not isinstance(prefix, dict):
        return 0.0
    value = prefix.get('observation_offset_sec', prefix.get(b'observation_offset_sec'))
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return -value * fps if math.isfinite(value) else 0.0


def align_prefix(prefix: np.ndarray, shift: float) -> np.ndarray | None:
    """Resample a `(n, 8)` prefix onto the new chunk's timeline: row `i` is the prefix at position `j = i + shift`.

    Joints are interpolated linearly between `prefix[floor(j)]` and `prefix[floor(j) + 1]`. The grip (0 or 1) is
    not interpolated: it is `prefix[floor(j + 0.5)]`, the command that plays for most of row `i`'s tick. A position
    below 0 holds `prefix[0]`. Rows run while `j <= n - 1`; None when no row fits.
    """
    prefix = np.asarray(prefix, dtype=np.float64)
    n = len(prefix)
    if n == 0 or not math.isfinite(shift):
        return None
    rows = int(math.floor(n - 1 - shift + 1e-9)) + 1 if shift > 0 else n
    if rows <= 0:
        return None
    j = np.clip(np.arange(rows) + shift, 0.0, n - 1)
    lo = np.floor(j + 1e-9).astype(int)
    lo = np.minimum(lo, n - 1)
    hi = np.minimum(lo + 1, n - 1)
    frac = np.clip(j - lo, 0.0, 1.0)[:, None]
    out = (1.0 - frac) * prefix[lo] + frac * prefix[hi]
    out[:, 7] = prefix[np.minimum(np.floor(j + 0.5 + 1e-9).astype(int), n - 1), 7]
    return out


def prefix_weights(horizon: int, d: int, n_prefix: int, tau: float = 2.0, soft: int = 4) -> np.ndarray:
    """Per-step inpaint weights, `(horizon,)`: 1 below d, exponential decay for `soft` steps, 0 after the prefix."""
    w = np.zeros(horizon, dtype=np.float64)
    if d <= 0:
        return w
    w[:d] = 1.0
    for i in range(d, min(d + soft, n_prefix, horizon)):
        w[i] = math.exp(-(i - d + 1) / tau)
    return w


def _vector(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    for attr in ('positions', 'joints'):
        if hasattr(value, attr):
            return np.asarray(getattr(value, attr), dtype=np.float64).reshape(-1)
    if isinstance(value, dict):
        for key in ('__cmd__', b'__cmd__'):
            if key in value:
                return _vector(value[key])
        for key in ('positions', b'positions', 'joints', b'joints'):
            if key in value:
                return np.asarray(value[key], dtype=np.float64).reshape(-1)
        return None
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    return arr if arr.size else None


def parse_prefix(prefix: Any, command_key: str = 'robot_command', grip_key: str = 'target_grip') -> np.ndarray | None:
    """The RTC `action_prefix` context as a `(n, 8)` array of [7 joints, grip in {0, 1}]; None if unusable.

    The context is `{'actions': [decoded commands, ...], 'chunk_offset_sec': ..., 'observation_offset_sec': ...}`;
    each decoded action holds a `JointPosition` under `robot_command` and a float under `target_grip`. A bare list
    of actions is accepted too.
    """
    if prefix is None:
        return None
    actions = prefix.get('actions') if isinstance(prefix, dict) else prefix
    if not actions:
        return None
    rows = []
    for action in actions:
        row = _row(action, command_key, grip_key)
        if row is None:
            return None
        rows.append(row)
    return np.stack(rows)


def _row(action: Any, command_key: str, grip_key: str) -> np.ndarray | None:
    """One prefix action as [7 joints, grip]: a decoded command dict, or an 8-vector model action."""
    if isinstance(action, dict):
        if command_key in action and grip_key in action:
            joints = _vector(action[command_key])
            grip = np.asarray(action[grip_key], dtype=np.float64).reshape(-1)
            if joints is None or joints.shape[0] < 7 or grip.size < 1:
                return None
            return np.concatenate([joints[:7], grip[:1]])
        for key in ('action', 'actions'):
            if key in action:
                return _row(action[key], command_key, grip_key)
        return None
    try:
        arr = np.asarray(action, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        return None
    return arr[:8].copy() if arr.size >= 8 else None


def describe(value: Any, depth: int = 0) -> str:
    """A short structural description of an RTC context value (types, keys, lengths), for a one-time log line."""
    if depth > 3:
        return '...'
    if isinstance(value, dict):
        items = list(value.items())[:6]
        return '{' + ', '.join(f'{k!r}: {describe(v, depth + 1)}' for k, v in items) + '}'
    if isinstance(value, (list, tuple)):
        head = describe(value[0], depth + 1) if value else ''
        return f'{type(value).__name__}[{len(value)}]({head})'
    if isinstance(value, np.ndarray):
        return f'ndarray{value.shape}'
    if hasattr(value, 'positions'):
        return f'{type(value).__name__}(positions={np.shape(value.positions)})'
    return type(value).__name__


def normalize_prefix(agent: Any, prefix: np.ndarray) -> np.ndarray | None:
    """Map `(n, 8)` robot-space actions into the model's normalized action space.

    Uses the inverse of the exact normalizer `agent._unnormalize_action` applies to the model output, so a model
    output `y` gives back `y` (up to float error). The grip goes back to the Robotiq scale (0 or 255) first.
    """
    post = getattr(agent, 'action_postprocessor', None)
    raw = np.asarray(prefix, dtype=np.float64).copy()
    raw[:, 7] = raw[:, 7] * ROBOTIQ_CLOSED
    if post is None:
        return raw
    norm = post._get_normalizer(post.action_normalizers, agent.norm_repo_id)
    if norm is None:
        return raw
    return np.asarray(norm.normalize(raw), dtype=np.float64)


def blend(trajectory, x0, prefix, weights, t: float):
    """`w * ((1 - t) * x0 + t * p) + (1 - w) * trajectory` on the prefix rows; torch tensors, `(B, H, A)`."""
    target = (1.0 - t) * x0 + t * prefix
    return weights * target + (1.0 - weights) * trajectory


def sample(velocity_fn: Callable, x0, steps: int, prefix=None, weights=None):
    """Euler flow sampling from noise `x0`, `(B, H, A)`, with optional prefix inpainting.

    `velocity_fn(trajectory, i)` returns the velocity at step i (t = i / steps). `prefix` is `(B, H, A)` (rows
    past the prefix may hold anything, their weight is 0) and `weights` is `(1, H, 1)` in the trajectory's dtype.
    Without a prefix this is exactly the upstream loop.
    """
    trajectory = x0
    dt = 1.0 / steps
    inpaint = prefix is not None and weights is not None
    for i in range(steps):
        if inpaint:
            trajectory = blend(trajectory, x0, prefix, weights, i / steps)
        trajectory = trajectory + dt * velocity_fn(trajectory, i)
    if inpaint:
        trajectory = blend(trajectory, x0, prefix, weights, 1.0)
    return trajectory


def install(model: Any) -> None:
    """Replace `model.generate_actions` with a copy of the upstream method that inpaints `model.rtc_inpaint`.

    `model.rtc_inpaint` is None (plain sampling) or `(prefix, weights)`: numpy arrays `(H, A)` (normalized) and
    `(H,)`. The caller sets it right before `get_action_chunk` and clears it after; the server runs one inference
    at a time under its lock. The backbone and the compiled `action_expert` are called exactly as upstream.
    """
    import inspect

    import torch

    model.rtc_inpaint = None
    model.rtc_zero_noise = False  # True: start the flow from zeros instead of Gaussian noise (`zero_noise`)
    model.rtc_noise_scale = 1.0  # initial-noise scale; != 1 only during a `stall_kick='noise'` re-sample
    # Upstream passes every backbone argument, defaults included; binding to its signature does the same.
    signature = inspect.signature(type(model).generate_actions)

    @torch.no_grad()
    def generate_actions(*args, **kwargs):
        bound = signature.bind(model, *args, **kwargs)
        bound.apply_defaults()
        forward_kwargs = dict(bound.arguments)
        forward_kwargs.pop('self', None)
        for name, param in signature.parameters.items():
            if param.kind is inspect.Parameter.VAR_KEYWORD:
                forward_kwargs.update(forward_kwargs.pop(name, {}))
        states = forward_kwargs.pop('states', None)
        num_steps = forward_kwargs.pop('num_steps', None)
        generator = forward_kwargs.pop('generator', None)
        if states is None:
            raise ValueError('States must be provided for action generation')
        encoder_attention_mask = model._get_encoder_attention_mask(
            forward_kwargs['input_ids'], forward_kwargs.get('attention_mask')
        )
        _, layer_states = model._run_backbone(
            collect_layer_hidden_states=True, output_hidden_states=False, **forward_kwargs
        )
        if layer_states is None:
            raise RuntimeError('Failed to capture hidden states for action generation.')
        layer_states = model._select_layer_states(layer_states)
        states = model.adapt_state_based_on_mode(states)
        steps = num_steps or model.config.flow_matching_num_steps
        batch_size = layer_states[0].shape[0]
        device = layer_states[0].device
        shape = (batch_size, model.config.action_horizon, model.config.action_dim)
        if model.rtc_zero_noise:
            x0 = torch.zeros(shape, device=device)
        else:
            x0 = torch.randn(shape, device=device, generator=generator)
            if model.rtc_noise_scale != 1.0:
                x0 = x0 * model.rtc_noise_scale

        def velocity(trajectory, i):
            t = torch.full((batch_size,), i / steps, device=device)
            return model.action_expert(
                trajectory,
                t,
                layer_states,
                encoder_attention_mask=encoder_attention_mask,
                state_embeddings=states,
                states_mode=model.config.states_mode,
            )

        prefix = weights = None
        if model.rtc_inpaint is not None:
            p, w = model.rtc_inpaint
            prefix = torch.as_tensor(p, dtype=x0.dtype, device=device).unsqueeze(0).expand_as(x0)
            weights = torch.as_tensor(w, dtype=x0.dtype, device=device).view(1, -1, 1)
        return sample(velocity, x0, steps, prefix, weights)

    model.generate_actions = generate_actions


def lead_tail(prev_chunk: np.ndarray, k: int, skipped: bool) -> np.ndarray:
    """The `k` actions the robot plays during the lead of the next call (`schedule='aligned'`), `(k, A)`.

    The router plays `prev_chunk[k:]` (keeping at least the last action), or the whole chunk for a session's first
    call (`skipped=False`). The evaluator sends the next call `lead` before the played chunk ends, but not before it
    starts, so when the played chunk is shorter than the lead (`len - k < k`) the call goes out at its start: the
    robot plays the whole played chunk and then holds its last action until the answer lands. The new chunk's
    first `k` actions (dropped by the router) are due over the same `k` steps, so this is what pins them.
    """
    played = prev_chunk[min(k, len(prev_chunk) - 1):] if skipped else prev_chunk
    r = min(k, len(played))
    tail = played[len(played) - r:]
    if r < k:
        tail = np.concatenate([tail, np.repeat(tail[-1:], k - r, axis=0)])
    return tail


def padded_prefix(prefix_norm: np.ndarray, horizon: int) -> np.ndarray:
    """`(n, A)` -> `(horizon, A)`: truncated or padded with its last row (padded rows get weight 0)."""
    out = np.empty((horizon, prefix_norm.shape[1]), dtype=np.float64)
    n = min(len(prefix_norm), horizon)
    out[:n] = prefix_norm[:n]
    out[n:] = prefix_norm[n - 1]
    return out
