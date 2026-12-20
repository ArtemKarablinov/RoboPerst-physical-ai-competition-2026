"""stage-src-s2suite-v4-guard: input tolerance and hold fallbacks for the stage-2 router (`droid_flux_suite_guard`).

On valid inputs nothing here changes an answer: the encoded observation, the route and the model's answer are those of
stage r3 (`droid_flux_suite`). The guard acts only where r3 would answer an error or a bad chunk:

- `normalise_frames`: an RGBA frame loses its alpha, a grayscale frame (H x W or H x W x 1) is repeated to three
  channels. A frame that is already H x W x 3 is passed as the same object.
- `GuardedSuiteObsCodec` (fix 1): r3's three observation codecs (MolmoBot, suite tag, FLUX fields) run isolated. A
  codec that fails writes its reason under `mb.FAULTS` instead of failing the request, so a MolmoBot input problem
  cannot fail a FLUX session and the reverse. A missing exterior is taken from the other exterior slot. A robot state
  that is missing, of the wrong length or not finite is a `state` fault. The router answers a hold for a fault on the
  session's own route (`RouterModel`, guard on).
- `check_chunk` (fix 3): an answer whose actions are not finite, too short, or outside the joint / gripper bounds.
- `GuardCodec`: outermost codec. An exception anywhere in the codec stack (camside included) becomes a fault request
  to the model, which answers a hold; the hold is decoded by the same action codec.
"""

from __future__ import annotations

import collections.abc as cabc
import logging
import math
from typing import Any

import numpy as np
from positronic import keys
from positronic.policy.codecs import ACTION
from positronic.policy.codecs.base import Codec

from roboperst import molmobot as mb

logger = logging.getLogger(__name__)

# Encoded-observation keys written only on a fault (never on valid inputs).
FAULTS = 'molmobot.guard_faults'  # {part: reason}; parts: 'molmobot', 'flux3', 'suite', 'state', 'codec'
HOLD_JOINTS = 'molmobot.guard_joints'  # the raw measured joints, as received
HOLD_GRIP = 'molmobot.guard_grip'  # the raw measured grip, as received
# Raw-request key added by the server's tolerant decode (`deserialise_tolerant`): {input key: reason} for every frame
# that did not decode; those frames arrive as None.
IMAGE_FAULTS = 'roboperst.image_faults'

IMAGE_KEYS = (keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2, keys.WRIST_IMAGE)
EXTERIOR_KEYS = (keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2)

# Joint limits: the union of Franka Panda and FR3 limits (rad). r3 (coordinator, 13 Nov, policy a): a joint beyond
# them is logged and counted (`limit_events`), never held or clipped, because MolmoBot sends e.g. joint 6 = 3.33 on
# open tasks, r3 passes it on and the simulator clamps it. The answer check (`check_chunk`) holds only on garbage: a
# non-finite value, a bad shape, a joint beyond JOINT_ABS (wrong units), or a gripper outside [GRIP_MIN, GRIP_MAX].
Q_MIN = np.array([-2.9007, -1.8326, -2.9007, -3.0718, -2.8973, -0.0175, -3.0159])
Q_MAX = np.array([2.9007, 1.8326, 2.9007, -0.0698, 2.8973, 4.5169, 3.0159])
JOINT_ABS = 2 * np.pi
GRIP_MIN, GRIP_MAX = -0.5, 1.5
# The joints a hold uses for an entry the request does not give and the session never gave (first call with a broken
# robot state): the Franka ready pose, which is where DROID and MolmoSpaces episodes start.
HOME_JOINTS = np.array([0.0, -0.785398, 0.0, -2.356194, 0.0, 1.570796, 0.785398])


def normalise_frame(value: Any) -> Any:
    """The frame as H x W x 3: alpha dropped, grayscale repeated. Anything else (None, already 3 channels, a shape
    that is not an image) is returned as it is, the same object."""
    if value is None:
        return value
    shape = getattr(value, 'shape', None)
    if shape is None:
        return value
    if len(shape) == 3 and shape[2] == 3:
        return value
    arr = np.asarray(value)
    if arr.ndim == 2 and min(arr.shape) > 0:
        return np.repeat(arr[:, :, None], 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] == 1:
        return np.repeat(arr, 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return np.ascontiguousarray(arr[:, :, :3])
    return value


def normalise_frames(inputs: cabc.Mapping) -> tuple[cabc.Mapping, list[str]]:
    """(inputs with every camera frame as H x W x 3, the keys changed). Unchanged inputs are returned as the same
    object; changed ones as a shallow copy."""
    changed = []
    out = None
    for key in IMAGE_KEYS:
        value = inputs.get(key)
        fixed = normalise_frame(value)
        if fixed is not value:
            if out is None:
                out = dict(inputs)
            out[key] = fixed
            changed.append(key)
    return (inputs if out is None else out), changed


def with_exterior(inputs: cabc.Mapping, key: str) -> cabc.Mapping:
    """`inputs` with `key` filled from the other exterior slot when only that one is present (same object otherwise)."""
    if inputs.get(key) is not None:
        return inputs
    other = keys.EXTERIOR_IMAGE_2 if key == keys.EXTERIOR_IMAGE else keys.EXTERIOR_IMAGE
    if inputs.get(other) is None:
        return inputs
    out = dict(inputs)
    out[key] = inputs[other]
    return out


def state_fault(inputs: cabc.Mapping, joints_key: str = keys.JOINTS, grip_key: str = keys.GRIP) -> str | None:
    """Why the robot state cannot be served (missing, wrong length, not finite), or None."""
    if joints_key not in inputs or inputs.get(joints_key) is None:
        return f'{joints_key} missing'
    if grip_key not in inputs or inputs.get(grip_key) is None:
        return f'{grip_key} missing'
    try:
        joints = np.asarray(inputs[joints_key], dtype=np.float64).reshape(-1)
        grip = np.asarray(inputs[grip_key], dtype=np.float64).reshape(-1)
    except Exception as e:  # noqa: BLE001
        return f'state unreadable ({type(e).__name__})'
    if joints.shape[0] != 7:
        return f'{joints_key} has {joints.shape[0]} values, expected 7'
    if grip.shape[0] < 1:
        return f'{grip_key} empty'
    if not np.all(np.isfinite(joints)):
        return f'{joints_key} not finite'
    if not math.isfinite(float(grip[0])):
        return f'{grip_key} not finite'
    return None


def short(e: BaseException, limit: int = 160) -> str:
    return f'{type(e).__name__}: {str(e)[:limit]}'


class BadFrame:
    """A frame whose JPEG did not decode (`deserialise_tolerant`), with the reason."""

    def __init__(self, reason: str):
        self.reason = reason

    def __repr__(self) -> str:
        return f'BadFrame({self.reason!r})'


def deserialise_tolerant(message: bytes, observation_key: str = 'observation') -> Any:
    """The server's `deserialise`, except that a JPEG frame which fails to decode does not fail the message.

    Every value decodes exactly as `positronic.offboard.protocol.deserialise` decodes it. A JPEG marker whose decode
    raises becomes None in the observation, and the observation gets `IMAGE_FAULTS` = {key: reason}. Anything else
    that fails to decode (not a JPEG frame) raises as before.
    """
    import msgpack
    from positronic.offboard import protocol as legacy
    from positronic_model_server import serialization

    def hook(obj):
        try:
            return legacy._unpack(obj)
        except Exception as e:  # noqa: BLE001
            if isinstance(obj, dict) and serialization._JPEG in obj:
                return BadFrame(short(e, 120))
            raise

    request = msgpack.unpackb(message, object_hook=hook)
    obs = request.get(observation_key) if isinstance(request, dict) else None
    if isinstance(obs, dict):
        bad = {k: v.reason for k, v in obs.items() if isinstance(v, BadFrame)}
        if bad:
            for k in bad:
                obs[k] = None
            obs[IMAGE_FAULTS] = bad
    return request


def fault_fields(inputs: cabc.Mapping, faults: dict[str, str]) -> dict[str, Any]:
    """What a fault request carries besides the faults: the task (for the route) and the raw state (for the hold)."""
    task = inputs.get(keys.TASK)
    return {FAULTS: dict(faults), mb.TASK: '' if task is None else str(task),
            HOLD_JOINTS: inputs.get(keys.JOINTS), HOLD_GRIP: inputs.get(keys.GRIP)}


class GuardedSuiteObsCodec(Codec):
    """r3's `router_flux_suite_obs` (MolmoBot & suite tag & per-suite FLUX fields), each part isolated (fix 1).

    Valid inputs encode exactly as r3: the same parts on the same inputs, merged in the same order. Meta, wire spec,
    training encoder and decode are those of r3's parallel codec.
    """

    def __init__(self, exterior_camera: str = keys.EXTERIOR_IMAGE):
        from roboperst.molmobot import codecs as mb_codecs
        from roboperst.molmobot.router import SuiteFluxObsCodec
        from roboperst.molmobot.suite import SuiteTagCodec

        self._exterior = exterior_camera
        self._mb = mb_codecs.molmobot_obs.override(exterior_camera=exterior_camera).instantiate()
        self._tag = SuiteTagCodec()
        self._flux = SuiteFluxObsCodec(exterior_camera)
        self._par = self._mb & self._tag & self._flux

    def encode(self, inputs: dict[str, Any]) -> dict[str, Any]:
        from roboperst.molmobot.suite import BOTH_EXTERIORS, UNKNOWN

        inputs, _ = normalise_frames(inputs)
        faults: dict[str, str] = {}
        if inputs.get(IMAGE_FAULTS):
            faults['image'] = '; '.join(f'{k}: {v}' for k, v in sorted(inputs[IMAGE_FAULTS].items()))[:300]
        state = state_fault(inputs)
        if state is not None:
            faults['state'] = state
        try:
            mbo = self._mb.encode(with_exterior(inputs, self._exterior))
        except Exception as e:  # noqa: BLE001 - a MolmoBot input problem must not fail a FLUX session
            faults['molmobot'] = short(e)
            mbo = {}
        try:
            tag = self._tag.encode(inputs)
        except Exception as e:  # noqa: BLE001
            faults['suite'] = short(e)
            tag = {mb.SUITE: UNKNOWN, mb.SUITE_EVIDENCE: f'error {short(e, 80)}'}
        try:
            both = (inputs.get(keys.EXTERIOR_IMAGE) is not None and inputs.get(keys.EXTERIOR_IMAGE_2) is not None
                    and tag[mb.SUITE] in BOTH_EXTERIORS)
            flux = self._flux._both if both else self._flux._dup
            fluxo = flux.encode(inputs if both else with_exterior(inputs, self._exterior))
        except Exception as e:  # noqa: BLE001 - a FLUX input problem must not fail a MolmoBot session
            faults['flux3'] = short(e)
            fluxo = {}
        out = {**mbo, **tag, **fluxo}
        if faults:
            out.update(fault_fields(inputs, faults))
        return out

    def decode(self, data: Any) -> Any:
        return self._par.decode(data)

    @property
    def training_encoder(self):
        return self._par.training_encoder

    @property
    def meta(self) -> dict[str, Any]:
        return self._par.meta

    def to_spec(self) -> dict[str, Any]:
        return self._par.to_spec()


def check_chunk(out: Any) -> tuple[str, str] | None:
    """(cause, reason) when a model answer cannot be played, else None. Causes: 'nonfinite', 'range', 'shape'."""
    if not isinstance(out, list) or not out:
        return 'shape', f'answer is {type(out).__name__} of length {len(out) if hasattr(out, "__len__") else "?"}'
    for i, step in enumerate(out):
        try:
            a = np.asarray(step[ACTION], dtype=np.float64).reshape(-1)
        except Exception as e:  # noqa: BLE001
            return 'shape', f'action {i} unreadable ({type(e).__name__})'
        if a.shape[0] < 8:
            return 'shape', f'action {i} has {a.shape[0]} values'
        if not np.all(np.isfinite(a[:8])):
            return 'nonfinite', f'action {i} not finite'
        q = a[:7]
        if np.any(np.abs(q) > JOINT_ABS):
            j = int(np.argmax(np.abs(q)))
            return 'range', f'action {i} joint {j} = {q[j]:.3f} beyond 2 pi'
        if not GRIP_MIN <= a[7] <= GRIP_MAX:
            return 'range', f'action {i} gripper = {a[7]:.3f} out of bounds'
    return None


def limit_events(out: Any) -> dict[int, float]:
    """{joint: the value farthest beyond the Panda-FR3 union limits} over an answer `check_chunk` accepted; {} when every
    joint is inside. Read-only, never raises."""
    found: dict[int, float] = {}
    try:
        for step in out:
            q = np.asarray(step[ACTION], dtype=np.float64).reshape(-1)[:7]
            over = np.maximum(Q_MIN - q, q - Q_MAX)
            for j in np.flatnonzero(over > 0):
                j = int(j)
                if j not in found or over[j] > max(Q_MIN[j] - found[j], found[j] - Q_MAX[j]):
                    found[j] = float(q[j])
    except Exception:  # noqa: BLE001 - logging only
        return found
    return found


def safe_joints(candidates: list[Any], last_known: np.ndarray | None) -> tuple[np.ndarray, int]:
    """Seven finite joints for a hold: the first candidate that reads as numbers, each missing or non-finite entry
    taken from `last_known`, else from `HOME_JOINTS`. Returns (joints, entries filled)."""
    joints = None
    for c in candidates:
        if c is None:
            continue
        try:
            joints = np.asarray(c, dtype=np.float64).reshape(-1)[:7]
            break
        except Exception:  # noqa: BLE001
            continue
    out = np.empty(7)
    filled = 0
    for i in range(7):
        v = joints[i] if joints is not None and i < joints.shape[0] else float('nan')
        if not math.isfinite(v):
            filled += 1
            v = last_known[i] if last_known is not None else HOME_JOINTS[i]
        out[i] = v
    return out, filled


def is_oom(e: BaseException) -> bool:
    return type(e).__name__ == 'OutOfMemoryError' or 'out of memory' in str(e).lower()


def free_cuda() -> None:
    """Return cached CUDA memory after an out-of-memory error (no-op without torch or CUDA)."""
    import sys

    torch = sys.modules.get('torch')
    try:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.warning('guard: CUDA cache emptied after an out-of-memory error')
    except Exception:  # noqa: BLE001
        logger.exception('guard: emptying the CUDA cache failed')


class GuardCodec(Codec):
    """The outermost server codec of `droid_flux_suite_guard`: frames normalised before everything else (camside
    included), and any exception of the codec stack answered with a hold.

    On an exception the model is called with a fault request (`fault_fields` with fault 'codec'): the router answers a
    hold from the raw state and the session's last commanded gripper, without the GPU, and the hold is decoded by the
    inner codec. Encoding, decoding, meta, training encoder and wire spec are the inner codec's.
    """

    def __init__(self, inner: Codec):
        self._inner = inner

    @property
    def inner(self) -> Codec:
        return self._inner

    def encode(self, data: dict) -> dict:
        return self._inner.encode(data)

    def decode(self, data: Any) -> Any:
        return self._inner.decode(data)

    @property
    def training_encoder(self):
        return self._inner.training_encoder

    @property
    def meta(self) -> dict:
        return self._inner.meta

    def to_spec(self) -> dict[str, Any]:
        return self._inner.to_spec()

    def wrap(self, function):
        if isinstance(function, cabc.Generator):
            return self._inner.wrap(function)
        inner_call = self._inner.wrap(function)
        logged: set[str] = set()

        def call(obs):
            try:
                fixed, changed = normalise_frames(obs)
                if changed and 'frames' not in logged:
                    logged.add('frames')
                    logger.warning(f'guard: frames normalised to 3 channels: {changed} (logged once per session)')
                return inner_call(fixed)
            except Exception as e:  # noqa: BLE001 - the episode goes on with a hold
                kind = type(e).__name__
                if kind not in logged:
                    logged.add(kind)
                    logger.warning(f'guard hold: codec failure {short(e)}', exc_info=True)
                else:
                    logger.warning(f'guard hold: codec failure {short(e)}')
                try:
                    request = fault_fields(obs if isinstance(obs, cabc.Mapping) else {}, {'codec': short(e)})
                    return self._inner.decode(function(request))
                except Exception:
                    logger.exception('guard: the hold for a codec failure failed too')
                    raise e from None

        return call
