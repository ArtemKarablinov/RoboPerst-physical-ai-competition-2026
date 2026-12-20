"""Positronic offboard server for MolmoBot-Pi0-DROID, proxied to a separate openpi backend.

    python -m roboperst.molmobot.pi0 droid_exterior_2 --model.backend_port=9100

Pi0 needs openpi and a patched transformers 4.53 under Python 3.11, which cannot share the Positronic venv.
`scripts/pi0_backend.py` serves the model from its own venv over openpi's websocket protocol; this module keeps
everything else identical to `roboperst.molmobot.server` (codecs, 15 Hz schedule, execute 8, joint step limit).

Per call, following `molmobot_pi0.eval.policies.pi.PiJointPosPolicy`:
- each camera frame: `resize_with_crop(360, 640)` then `resize_with_pad(224, 224)`; no history frames;
- state: 7 joints and the first-finger gripper qpos (the codec already sends `grip × 0.824033`);
- output: 16 × [7 absolute joints, gripper in 0..1]; the first `execute_steps` are executed, the joint plan is
  limited to `max_joint_delta` per step, and the gripper stays continuous (clipped to 0..1), as in the reference.

`OPENPI_CLIENT_SRC` points at `openpi-client/src` when `openpi_client` is not installed.
"""

import logging
import os
import sys
import threading
import time
from typing import Any

import configuronic as cfn
import numpy as np
from PIL import Image
from pimm.logging import init_logging
from positronic.offboard.server import serve
from positronic.offboard.server_utils import warmup
from positronic.offboard.spec import Model
from positronic.policy.codecs import ACTION

from roboperst import molmobot as mb
from roboperst.molmobot.model import limit_joint_steps, warm_observation
from roboperst.molmobot.server import droid, droid_exterior_2

logger = logging.getLogger(__name__)

_CLIENT_SRC = os.environ.get('OPENPI_CLIENT_SRC', '/home/jovyan/roboperst-demo/openpi-source/packages/openpi-client/src')


def _client_modules():
    try:
        from openpi_client import image_tools, websocket_client_policy
    except ImportError:
        sys.path.insert(0, _CLIENT_SRC)
        from openpi_client import image_tools, websocket_client_policy
    return image_tools, websocket_client_policy


def resize_with_crop(img: np.ndarray, height: int, width: int) -> np.ndarray:
    """Scale to cover `height × width` (bilinear), then centre-crop. Copy of `molmobot_pi0.eval.utils`."""
    cur_h, cur_w = img.shape[:2]
    if (cur_h, cur_w) == (height, width):
        return img
    scale = max(height / cur_h, width / cur_w)
    new_h, new_w = max(height, round(cur_h * scale)), max(width, round(cur_w * scale))
    resized = np.asarray(Image.fromarray(img).resize((new_w, new_h), resample=Image.BILINEAR))
    top, left = (new_h - height) // 2, (new_w - width) // 2
    return resized[top : top + height, left : left + width]


class Pi0Model(Model):
    """MolmoBot-Pi0-DROID behind Positronic's offboard `Model` interface (inference in the backend)."""

    def __init__(
        self,
        *,
        host: str = '127.0.0.1',
        port: int = 9100,
        execute_steps: int = 8,
        max_joint_delta: float | None = 0.2,
        seed: int | None = None,
        connect_timeout_s: float = 900.0,
    ):
        self._image_tools, client_mod = _client_modules()
        deadline = time.monotonic() + connect_timeout_s
        while True:
            try:
                self._client = client_mod.WebsocketClientPolicy(host=host, port=port)
                break
            except Exception as e:  # backend still loading
                if time.monotonic() > deadline:
                    raise RuntimeError(f'Pi0 backend at {host}:{port} not reachable') from e
                time.sleep(5)
        self._lock = threading.Lock()
        self._execute_steps = execute_steps
        self._max_joint_delta = max_joint_delta
        self._seed = seed
        self._calls: dict[str, int] = {}
        backend = self._client.get_server_metadata() or {}
        self._meta = {
            'type': 'molmobot-pi0',
            'checkpoint_id': backend.get('model', 'MolmoBot-Pi0-DROID'),
            'model_id': backend.get('model', 'MolmoBot-Pi0-DROID'),
            'execute_steps': execute_steps,
            'max_joint_delta': max_joint_delta,
            'num_flow_steps': backend.get('num_steps'),
            'use_history': False,
        }

    def _image(self, img: np.ndarray) -> np.ndarray:
        img = resize_with_crop(np.ascontiguousarray(img, dtype=np.uint8), 360, 640)
        return np.asarray(self._image_tools.resize_with_pad(img, 224, 224), dtype=np.uint8)

    def __call__(self, obs: dict[str, Any], *, session_id: str) -> list[dict[str, Any]]:
        calls = self._calls.get(session_id, 0)
        state = np.asarray(obs[mb.STATE], dtype=np.float32).reshape(-1)
        request = {
            'observation/exterior_image_1_left': self._image(obs[mb.EXO_IMAGE]),
            'observation/wrist_image_left': self._image(obs[mb.WRIST_IMAGE]),
            'observation/joint_position': state[:7].copy(),
            'observation/gripper_position': state[7:8].copy(),
            'prompt': str(obs.get(mb.TASK, '')),
        }
        if self._seed is not None:
            request['seed'] = int(self._seed * 1_000_003 + calls)
        with self._lock:
            out = self._client.infer(request)
        self._calls[session_id] = calls + 1

        chunk = np.asarray(out['actions'], dtype=np.float64)[: self._execute_steps]
        joints = limit_joint_steps(chunk[:, :7], state[:7], self._max_joint_delta)
        grip = np.clip(chunk[:, 7], 0.0, 1.0)
        return [{ACTION: np.concatenate([joints[t], grip[t : t + 1]])} for t in range(len(chunk))]

    def end_session(self, session_id: str) -> None:
        self._calls.pop(session_id, None)

    def meta(self) -> dict[str, Any]:
        return dict(self._meta)

    def close(self) -> None:
        self._calls.clear()


@cfn.config(backend_host='127.0.0.1', backend_port=9100, execute_steps=8, max_joint_delta=0.2, seed=None)
def pi0_model(backend_host: str, backend_port: int, execute_steps: int, max_joint_delta: float | None,
              seed: int | None) -> Model:
    logger.info(f'Connecting to the Pi0 backend at {backend_host}:{backend_port}')
    policy = Pi0Model(host=backend_host, port=backend_port, execute_steps=execute_steps,
                      max_joint_delta=max_joint_delta, seed=seed)
    warmup(policy, warm_observation())
    return policy


COMMANDS = {
    **{k: serve.override(model=pi0_model, pipeline=droid) for k in ('', 'serve', 'droid')},
    'droid_exterior_2': serve.override(model=pi0_model, pipeline=droid_exterior_2),
}


if __name__ == '__main__':
    init_logging()
    cfn.cli(COMMANDS)
