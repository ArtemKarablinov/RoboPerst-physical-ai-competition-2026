"""Per-session shoulder-camera side choice for the MolmoBot route (idea C, fork-1 adapter; model by fork-2).

The board feeds the two shoulder cameras in a random slot order. MolmoBot reads one raw exterior key, set by the
router pipeline:
- `droid` (every board image we built, MOLMOBOT_PIPELINE=droid): `image.exterior`;
- `droid_exterior_2` (our local HB50 / lbcal runs, where the sim puts the left shoulder in `image.exterior_2`):
  `image.exterior_2`.
At a session's first call this codec scores both raw exterior frames with fork-2's camera-side CNN
(`roboperst.camside`, vendored unchanged) and, when the left camera is clearly in the other raw key, gives MolmoBot
that other frame for every call of the session. Under `droid` that is margin <= -threshold (left in
`image.exterior_2`); under `droid_exterior_2` it is margin >= +threshold (left in `image.exterior`).

Scope (`--pipeline.camside_scope`):
- 'molmobot' (default): only the MolmoBot input changes. The swap replaces `mb.EXO_IMAGE` in the encoded observation,
  after the router codec ran; the raw observation, and so the MolmoAct2 route (open / close / next_to), keeps today's
  mapping.
- 'all': on a swapped session the two raw exterior frames trade keys before the router codec, so both routes follow.
The decision is computed and logged for every session, whichever route it takes. At the session's first MolmoBot
input the codec also logs a sha1 of the frame fed to MolmoBot and of the raw frame the classifier called left
(`camside first input`, `fed_is_left`), so a run can check the swap end to end. Any failure while deciding (an
exception, a missing key, a single exterior frame, a NaN margin) keeps today's mapping and logs the reason.

The hook: `positronic.offboard.server` calls `pipeline.codec.wrap(infer)` once per session, so the closures that
`wrap` returns hold that session's choice. Encoding, decoding, meta and the wire spec are the inner codec's.

Off by default: the router builds this codec only with `--pipeline.camside=<weights.pt>`.
"""

from __future__ import annotations

import collections.abc as cabc
import hashlib
import logging
import threading
import time
from typing import Any

from positronic import keys
from positronic.policy.codecs.base import Codec

from roboperst import molmobot as mb
from roboperst.molmobot import codecs as mb_codecs

logger = logging.getLogger(__name__)

EXTERIOR_KEYS = (keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2)
SCOPES = ('molmobot', 'all')


def frame_sha1(frame: Any) -> str:
    import numpy as np

    return hashlib.sha1(np.ascontiguousarray(frame).tobytes()).hexdigest()


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


class TorchPairScorer:
    """fork-2's `CamSide` on the CPU. `scorer(exterior, exterior_2)` -> margin; > 0 means the left shoulder camera
    is in `image.exterior` (`roboperst.camside.score_pair`)."""

    def __init__(self, model: Any, sha256: str):
        self.model, self.sha256 = model, sha256

    @classmethod
    def load(cls, path: str, sha256: str | None = None) -> TorchPairScorer:
        import torch

        from roboperst import camside as cs

        digest = file_sha256(path)
        if sha256 is not None and digest != sha256.lower():
            raise ValueError(f'camside weights {path}: sha256 {digest} != expected {sha256}')
        state = torch.load(path, map_location='cpu', weights_only=True)  # a plain state_dict, no pickled code
        model = cs.CamSide()
        model.load_state_dict(state)
        return cls(model.eval(), digest)

    def __call__(self, exterior: Any, exterior_2: Any) -> float:
        from roboperst import camside as cs

        return cs.score_pair(self.model, exterior, exterior_2)[1]


class CameraSideCodec(Codec):
    """Wrap the router's server codec; per session, give MolmoBot the left shoulder camera.

    - `scorer(exterior, exterior_2)` -> margin, > 0 when the left camera is in `image.exterior`.
    - `mb_source_key`: the raw key the MolmoBot codec reads into `mb.EXO_IMAGE` (`image.exterior_2` under
      `droid_exterior_2`); `other_key` is the other exterior key.
    - `margin`: |score| below it keeps today's mapping (`low_margin`).
    - `scope`: 'molmobot' swaps only MolmoBot's encoded frame; 'all' swaps the raw exterior frames before the inner
      codec, so every route follows.
    - Any failure while deciding keeps today's mapping and is logged with its reason (`missing_key`,
      `single_exterior`, `error`); it never fails the session.
    """

    def __init__(self, inner: Codec, scorer: cabc.Callable[[Any, Any], float], mb_source_key: str, margin: float,
                 scope: str = 'molmobot'):
        if mb_source_key not in EXTERIOR_KEYS:
            raise ValueError(f'mb_source_key must be one of {EXTERIOR_KEYS}, got {mb_source_key!r}')
        if not margin >= 0:
            raise ValueError(f'margin must be >= 0, got {margin}')
        if scope not in SCOPES:
            raise ValueError(f'scope must be one of {SCOPES}, got {scope!r}')
        self._scope = scope
        self._inner = inner
        self._scorer = scorer
        self._source_key = mb_source_key
        self._other_key = keys.EXTERIOR_IMAGE if mb_source_key == keys.EXTERIOR_IMAGE_2 else keys.EXTERIOR_IMAGE_2
        self._margin = float(margin)
        self._lock = threading.Lock()
        self.counts = {'sessions': 0, 'swapped': 0, 'kept': 0, 'low_margin': 0, 'errors': 0}
        self.records: list[dict[str, Any]] = []  # one per session, in decision order

    # The inner codec's behaviour, unchanged.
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

    def _count(self, key: str) -> None:
        with self._lock:
            self.counts[key] += 1

    def _fallback(self, record: dict[str, Any], reason: str, detail: str) -> tuple[bool, dict[str, Any]]:
        self._count('errors')
        record.update(choice='kept', reason=reason, detail=detail)
        logger.error(f'camside session choice: {record} (today\'s mapping kept)')
        return False, record

    def decide(self, obs: cabc.Mapping) -> tuple[bool, dict[str, Any]]:
        """(swap, record) for one session's first observation. Every outcome is logged and kept in `records`."""
        self._count('sessions')
        record: dict[str, Any] = {'scope': self._scope, 'mb_source_key': self._source_key}
        with self._lock:
            self.records.append(record)
        try:
            present = [k for k in EXTERIOR_KEYS if obs.get(k) is not None]
        except Exception as e:  # noqa: BLE001 - not a mapping we can read
            return self._fallback(record, 'error', repr(e))
        if len(present) == 1:
            return self._fallback(record, 'single_exterior', f'only {present[0]}')
        if not present:
            return self._fallback(record, 'missing_key', f'neither of {EXTERIOR_KEYS}')
        t0 = time.monotonic()
        try:
            m = float(self._scorer(obs[keys.EXTERIOR_IMAGE], obs[keys.EXTERIOR_IMAGE_2]))
            if m != m:  # NaN
                raise ValueError('margin is NaN')
        except Exception as e:  # noqa: BLE001 - a bad frame must not fail the episode
            return self._fallback(record, 'error', repr(e))
        record['score_ms'] = round(1000 * (time.monotonic() - t0), 1)
        # m > 0: the left camera is in image.exterior. Signed so that > 0 means "left is in the other key".
        toward_other = m if self._source_key == keys.EXTERIOR_IMAGE_2 else -m
        record['margin_exterior_minus_exterior_2'] = round(m, 3)
        record['left_key'] = keys.EXTERIOR_IMAGE if m > 0 else keys.EXTERIOR_IMAGE_2
        if abs(m) < self._margin:
            self._count('low_margin')
            record.update(choice='kept', reason='low_margin')
        elif toward_other > 0:
            self._count('swapped')
            record.update(choice='swapped', reason='left_in_other_key')
        else:
            self._count('kept')
            record.update(choice='kept', reason='left_in_source_key')
        logger.info(f'camside session choice: {record}')
        return record['choice'] == 'swapped', record

    def _probe(self, record: dict[str, Any], raw: cabc.Mapping, encoded: cabc.Mapping) -> None:
        """First MolmoBot input of a session: hash what MolmoBot gets against the raw frame called left."""
        try:
            t0 = time.monotonic()
            fed = frame_sha1(encoded[mb.EXO_IMAGE])
            probe = {'fed_key_sha1': fed[:16]}
            left_key = record.get('left_key')
            if left_key is not None and raw.get(left_key) is not None:
                left = frame_sha1(raw[left_key])
                probe.update(left_sha1=left[:16], fed_is_left=fed == left)
            probe['probe_ms'] = round(1000 * (time.monotonic() - t0), 1)
        except Exception as e:  # noqa: BLE001 - logging must not fail the session
            probe = {'probe_error': repr(e)}
        record.update(probe)
        logger.info(f'camside first input: {record}')

    def wrap(self, function):
        if isinstance(function, cabc.Generator):
            logger.warning('camside: a processor-run wrap has no per-session hook; mapping kept as it arrives')
            return self._inner.wrap(function)
        state: dict[str, Any] = {}

        def fed(encoded):
            # Calls are synchronous: state['obs'] is the caller's raw observation this encode came from.
            if self._scope == 'molmobot' and state['swap'] and mb.EXO_IMAGE in encoded:
                try:  # stage-src-s2suite-v4-guard: a bad other frame keeps today's frame instead of failing the call
                    frame = mb_codecs._image(self._other_key, state['obs'])
                except Exception as e:  # noqa: BLE001
                    if not state.get('swap_failed'):
                        state['swap_failed'] = True
                        logger.error(f'camside: swap frame {self._other_key} unusable ({e!r}); today\'s frame kept '
                                     f'(logged once per session)')
                else:
                    encoded = dict(encoded)
                    encoded[mb.EXO_IMAGE] = frame
            if not state.get('probed'):
                state['probed'] = True
                self._probe(state['record'], state['obs'], encoded)
            return function(encoded)

        inner_call = self._inner.wrap(fed)

        def call(obs):
            if 'swap' not in state:
                state['swap'], state['record'] = self.decide(obs)
            state['obs'] = obs
            if self._scope == 'all' and state['swap']:
                obs = dict(obs)
                ext, ext_2 = obs[keys.EXTERIOR_IMAGE], obs[keys.EXTERIOR_IMAGE_2]
                obs[keys.EXTERIOR_IMAGE], obs[keys.EXTERIOR_IMAGE_2] = ext_2, ext
            try:
                return inner_call(obs)
            finally:
                state.pop('obs', None)

        return call
