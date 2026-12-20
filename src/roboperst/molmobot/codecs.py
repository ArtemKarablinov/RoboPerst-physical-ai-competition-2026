"""Codecs between Positronic MolmoSpaces observations and MolmoBot-DROID inputs and outputs.

Cameras: MolmoBot-DROID was evaluated by Ai2 on one exterior camera, `droid_shoulder_light_randomization`.
Positronic's MolmoSpaces left shoulder slot is that camera. Which side lands in `image.exterior` is
randomized once per run by seed: on the leaderboard runs we inspected it is the left shoulder; a local
run with seed 0 puts the left shoulder in `image.exterior_2`. `exterior_camera` picks the key.

State: positronic's grip is `clip(first_finger_qpos / 0.824033, 0, 1)`, so the raw finger position the
checkpoint reads is `grip * 0.824033`. A fully closed finger can read up to about 0.87 in MolmoSpaces;
that part above 0.824 is lost to positronic's clip.

Action: the model emits `[7 absolute joints, grip in {0, 1}]`, which decodes straight into a
`JointPosition` command and a target grip.
"""

from typing import Any

import configuronic as cfn
import numpy as np
from positronic import keys
from positronic.cfg import codecs
from positronic.policy.codecs import Codec

from roboperst import molmobot as mb
from roboperst.molmobot.model import GRIPPER_QPOS_CLOSED

RTC_PREFIX = 'action_prefix'
RTC_LATENCY = 'estimated_latency_sec'


def _image(key: str, inputs: dict[str, Any]) -> np.ndarray:
    frame = np.asarray(inputs[key])
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError(f"Image '{key}' must be HWC with 3 channels, got {frame.shape}")
    return frame


class MolmoBotObservationCodec(Codec):
    def __init__(
        self,
        exterior_camera: str = keys.EXTERIOR_IMAGE,
        wrist_camera: str = keys.WRIST_IMAGE,
        joint_key: str = keys.JOINTS,
        grip_key: str = keys.GRIP,
    ):
        self._exterior = exterior_camera
        self._wrist = wrist_camera
        self._joint_key = joint_key
        self._grip_key = grip_key

    def encode(self, inputs: dict[str, Any]) -> dict[str, Any]:
        joints = np.asarray(inputs[self._joint_key], dtype=np.float32).reshape(-1)
        grip = np.asarray(inputs[self._grip_key], dtype=np.float32).reshape(-1)[:1]
        if joints.shape[0] != 7:
            raise ValueError(f'MolmoBot-DROID expects 7 arm joints, got {joints.shape[0]}')
        out = {
            mb.EXO_IMAGE: _image(self._exterior, inputs),
            mb.WRIST_IMAGE: _image(self._wrist, inputs),
            mb.STATE: np.concatenate([joints, grip * GRIPPER_QPOS_CLOSED]).astype(np.float32),
            mb.TASK: inputs.get(keys.TASK, ''),
        }
        # RTC context (positronic >= 0.4.3 `RTCSchedule`): absent with the chunked schedules.
        if inputs.get(RTC_PREFIX) is not None:
            out[mb.PREFIX] = inputs[RTC_PREFIX]
        if inputs.get(RTC_LATENCY) is not None:
            out[mb.LATENCY] = float(inputs[RTC_LATENCY])
        return out


molmobot_obs = cfn.Config(MolmoBotObservationCodec)

_action = codecs.absolute_joints_action.override(tgt_joints_key=keys.TARGET_JOINTS, tgt_grip_key=keys.TARGET_GRIP)

# MolmoBot-DROID runs at 66 ms per step (15 Hz) in MolmoSpaces. The simulator ignores the control mode that
# `droid_execution` sets; it is kept for parity with the MolmoAct2 DROID codec.
droid = codecs.compose.override(
    obs=molmobot_obs, action=codecs.droid_execution.override(action=_action), training_fps=15.0
)
# The left shoulder in the second exterior slot, as a local run with seed 0 lays the cameras out.
droid_exterior_2 = droid.override(**{'obs.exterior_camera': keys.EXTERIOR_IMAGE_2})
