"""Which stage-2 suite a request comes from: RoboLab-120, MolmoSpaces, or neither (the real robot).

Stage 2 serves both suites from one image, so the router needs the suite of each session. The camera count alone is
not enough: positronic's RoboLab eval defaults to `WRIST_LEFT_RIGHT` (two over-shoulder exteriors and a wrist), the
same count as MolmoSpaces. `detect_suite` reads three kinds of evidence, strongest first:

1. `descriptor`: the evaluator's harness adds `inputs['descriptor']` (positronic `keys.DESCRIPTOR`), the
   embodiment's descriptor, to every request. From positronic's source it is `remote.robolab.droid` for RoboLab and
   `remote.molmo_spaces.droid` for MolmoSpaces. Not yet seen on the wire. A descriptor that is present (not None,
   not blank) but names neither simulator gives `robot` (stage2-suite-v2, fix 2d): the finale's real robot runs the
   same image, and the router sends such a session to FLUX for every prompt, at 1.0x, with both exteriors.
   Guard: under such a descriptor, a (352, 624) frame still gives `molmo_spaces`, so an unexpected spelling of the
   MolmoSpaces descriptor cannot send its sessions to FLUX. The cost: a robot whose cameras arrive as 624 x 352
   would be served as MolmoSpaces.
2. Frame shape: the client stack bounds every image to 640 x 640 (`TransformImages(640, 640, BOUND)`) before it is
   sent. RoboLab renders 1280 x 720, which arrives as 640 x 360 (H, W = 360, 640); MolmoSpaces renders 624 x 352
   frames, which arrive unchanged (352, 624). A raw 720 x 1280 frame is also read as RoboLab.
3. Camera count: no `image.exterior_2` reads as RoboLab (`WRIST_LEFT` / `WRIST_RIGHT`), two exteriors as
   MolmoSpaces. Weak: RoboLab's default also has two.

Nothing conclusive gives `unknown`, which the router treats as MolmoSpaces (the stage-1 behaviour). So does a
request with no descriptor whose frame size is not listed and which has two exteriors: it is more likely a
MolmoSpaces task with new camera settings than a robot.
"""

from typing import Any

import numpy as np
from positronic import keys
from positronic.policy.codecs import Codec

from roboperst import molmobot as mb

ROBOLAB = 'robolab'
MOLMO_SPACES = 'molmo_spaces'
ROBOT = 'robot'
UNKNOWN = 'unknown'
SUITES = (ROBOLAB, MOLMO_SPACES, ROBOT, UNKNOWN)
# The suites whose FLUX request carries both exteriors when there are two (`router.SuiteFluxObsCodec`).
BOTH_EXTERIORS = (ROBOLAB, ROBOT)

DESCRIPTOR = getattr(keys, 'DESCRIPTOR', 'descriptor')
# (H, W) of the frames the server receives, per suite.
FRAME_SHAPES = {
    (360, 640): ROBOLAB,  # 1280 x 720 bounded to 640 x 640
    (720, 1280): ROBOLAB,  # raw, if a client sends it unbounded
    (352, 624): MOLMO_SPACES,
}
MOLMO_SPACES_HW = (352, 624)


def _descriptor_suite(descriptor: Any) -> str | None:
    """The suite a descriptor names; `robot` for a present descriptor that names neither simulator; None when absent.

    Absent is None or a blank string. Anything else is read as text (`str`), so a non-string descriptor that names a
    simulator still counts as that simulator.
    """
    if descriptor is None:
        return None
    d = (descriptor if isinstance(descriptor, str) else str(descriptor)).strip().lower()
    if not d:
        return None
    if 'robolab' in d:
        return ROBOLAB
    if 'molmo_spaces' in d or 'molmospaces' in d:
        return MOLMO_SPACES
    return ROBOT


def _frame_hw(frame: Any) -> tuple[int, int] | None:
    shape = getattr(frame, 'shape', None)
    if shape is None:
        try:
            shape = np.asarray(frame).shape
        except Exception:
            return None
    return (int(shape[0]), int(shape[1])) if len(shape) >= 2 else None


def describe_inputs(inputs: dict[str, Any]) -> str:
    """The raw descriptor, the (H, W) of each camera frame and the sorted input key names, for the session log."""
    frames = []
    for key in (keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2, keys.WRIST_IMAGE):
        if inputs.get(key) is not None:
            hw = _frame_hw(inputs[key])
            frames.append(f'{key}={hw[0]}x{hw[1]}' if hw else f'{key}=?')
    descriptor = repr(inputs.get(DESCRIPTOR))[:120]
    return f'descriptor={descriptor} frames=[{",".join(frames)}] keys=[{",".join(sorted(map(str, inputs)))}]'


def detect_suite(inputs: dict[str, Any]) -> tuple[str, str]:
    """`(suite, evidence)`: suite is one of `SUITES`, evidence names what decided it (for the session log)."""
    descriptor = inputs.get(DESCRIPTOR)
    suite = _descriptor_suite(descriptor)
    if suite == ROBOT:
        # Guard (coordinator, 10 Nov): MolmoSpaces frames under a descriptor that names neither simulator still mean
        # MolmoSpaces, so a descriptor spelt in a way we do not expect cannot send every MolmoSpaces session to FLUX.
        for key in (keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE_2):
            if inputs.get(key) is not None and _frame_hw(inputs[key]) == MOLMO_SPACES_HW:
                h, w = MOLMO_SPACES_HW
                return MOLMO_SPACES, f'{key}={h}x{w} (descriptor={descriptor} names neither simulator)'
    if suite:
        return suite, f'descriptor={descriptor}'
    for key in (keys.EXTERIOR_IMAGE, keys.WRIST_IMAGE, keys.EXTERIOR_IMAGE_2):
        if inputs.get(key) is None:
            continue
        hw = _frame_hw(inputs[key])
        if hw in FRAME_SHAPES:
            return FRAME_SHAPES[hw], f'{key}={hw[0]}x{hw[1]}'
    if inputs.get(keys.EXTERIOR_IMAGE) is not None:
        if inputs.get(keys.EXTERIOR_IMAGE_2) is None:
            return ROBOLAB, 'cameras=1 exterior'
        return MOLMO_SPACES, 'cameras=2 exteriors'
    return UNKNOWN, 'no evidence'


class SuiteTagCodec(Codec):
    """Writes the detected suite, its evidence and what the request carried into the encoded observation
    (`mb.SUITE`, `mb.SUITE_EVIDENCE`, `mb.SUITE_INPUTS`).

    It declares no metadata, so composing it with `&` leaves the session meta unchanged.
    """

    def encode(self, inputs: dict[str, Any]) -> dict[str, Any]:
        suite, evidence = detect_suite(inputs)
        return {mb.SUITE: suite, mb.SUITE_EVIDENCE: evidence, mb.SUITE_INPUTS: describe_inputs(inputs)}
