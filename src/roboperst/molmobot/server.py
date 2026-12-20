"""Positronic offboard server for MolmoBot-DROID.

    python -m roboperst.molmobot.server                       # exterior camera = image.exterior
    python -m roboperst.molmobot.server droid_exterior_2      # exterior camera = image.exterior_2
    python -m roboperst.molmobot.server --model.checkpoint_dir=/opt/molmobot/MolmoBot-DROID-bf16

Environment: `MOLMOBOT_SRC` points at the `MolmoBot/MolmoBot` checkout, `MOLMOBOT_CHECKPOINT` at the bf16
shard directory, `MOLMOBOT_DEPS` (optional) at extra pure-Python packages.
"""

import logging
import os
import time

import configuronic as cfn
from pimm.logging import init_logging
from positronic.offboard.server import serve
from positronic.offboard.server_utils import warmup
from positronic.offboard.spec import Model, PolicyDeployment
from positronic.policy import Codec, Sequential
from positronic.policy.codecs import ResizeMode, TransformImages
from positronic.policy.processors import ChunkedSchedule

from roboperst.molmobot import codecs as mb_codecs
from roboperst.molmobot.model import MolmoBotModel, warm_compiled_head, warm_observation

logger = logging.getLogger(__name__)

DEFAULT_CHECKPOINT = os.environ.get('MOLMOBOT_CHECKPOINT', '/opt/molmobot/MolmoBot-DROID-bf16')


@cfn.config(
    checkpoint_dir=DEFAULT_CHECKPOINT,
    device='cuda',
    num_flow_steps=None,
    execute_steps=8,
    max_joint_delta=0.2,
    seed=None,
    use_history=True,
    compile_head=None,
    warm_tasks=os.environ.get('MOLMOBOT_WARM_TASKS'),
)
def molmobot_model(
    checkpoint_dir: str,
    device: str,
    num_flow_steps: int | None,
    execute_steps: int,
    max_joint_delta: float | None,
    seed: int | None,
    use_history: bool,
    compile_head: str | None,
    warm_tasks: str | None,
) -> Model:
    """`warm_tasks`: a JSON task list (a list of strings, or `{"episodes": [{"task": ...}]}`); with a compiled head
    the server warms every sequence length those tasks and a generic prompt sweep produce before it serves."""
    logger.info(f'Loading MolmoBot from {checkpoint_dir} on {device}')
    policy = MolmoBotModel(
        checkpoint_dir,
        device=device,
        num_flow_steps=num_flow_steps,
        execute_steps=execute_steps,
        max_joint_delta=max_joint_delta,
        seed=seed,
        use_history=use_history,
        compile_head=compile_head,
    )
    t0 = time.monotonic()
    warmup(policy, warm_observation())
    logger.info(f'first warmup call done in {time.monotonic() - t0:.1f}s')
    if compile_head:
        warm_compiled_head(policy, warm_tasks)
    return policy


# The model returns `execute_steps` actions itself, so the schedule needs no horizon.
@cfn.config(codec=mb_codecs.droid)
def pipeline(codec: Codec, fps: float = 15.0, horizon_sec: float | None = None, compress_images: bool = False):
    return PolicyDeployment(
        Sequential(ChunkedSchedule(fps, horizon_sec), TransformImages(640, 640, mode=ResizeMode.BOUND)),
        codec,
        compress_images=compress_images,
    )


droid = pipeline
droid_exterior_2 = pipeline.override(codec=mb_codecs.droid_exterior_2)

COMMANDS = {
    **{k: serve.override(model=molmobot_model, pipeline=droid) for k in ('', 'serve', 'droid')},
    'droid_exterior_2': serve.override(model=molmobot_model, pipeline=droid_exterior_2),
}


if __name__ == '__main__':
    init_logging()
    cfn.cli(COMMANDS)
