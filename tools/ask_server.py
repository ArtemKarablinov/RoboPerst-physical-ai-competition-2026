"""Ask a running server for actions, the way the evaluator does, and show which model answered.

    docker exec -i roboperst /positronic/.venv/bin/python - < tools/ask_server.py

It opens one session for each kind of request and sends two calls. The images are noise, so the motions mean nothing:
this only checks that both models answer and that the router picks the right one.
"""
import os
import time

import numpy as np
from positronic import keys
from positronic.offboard.client import InferenceClient
from positronic_wire import wire
from positronic_wire.websocket import WebsocketClientWire

HOUSE, ROBOT = (352, 624), (360, 640)  # image height and width: MolmoSpaces; RoboLab and the real robot
CASES = [  # what the request looks like, image size, environment name, instruction, the model we expect
    ('MolmoSpaces, pick', HOUSE, 'remote.molmo_spaces.droid', 'pick up the mug', 'MolmoBot'),
    ('MolmoSpaces, close', HOUSE, 'remote.molmo_spaces.droid', 'close the drawer', 'FLUX'),
    ('RoboLab', ROBOT, 'remote.robolab.droid', 'Put the banana in the bowl', 'FLUX'),
    ('real robot, no environment name', ROBOT, '', 'Place the fork in the cup', 'FLUX'),
    ('real robot, unknown name', ROBOT, 'some.robot', 'Put the spoon in the bowl', 'FLUX'),
]
HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785], np.float32)
FLUX_CHUNK = 32  # FLUX answers with 32 actions, MolmoBot with at most 16

token = os.environ.get('AUTH_TOKEN')
client = InferenceClient(WebsocketClientWire(), wire.HostPortAddress('127.0.0.1', 8000, wire.SESSION_PATH, ''),
                         headers={'Authorization': f'Bearer {token}'} if token else None)
rng, failed = np.random.default_rng(0), 0
for name, size, environment, task, expected in CASES:
    session = client.new_session()
    try:
        for _ in range(2):
            observation = {key: rng.integers(0, 255, (*size, 3), np.uint8)
                           for key in (keys.EXTERIOR_IMAGE, keys.EXTERIOR_IMAGE_2, keys.WRIST_IMAGE)}
            observation |= {keys.JOINTS: HOME, keys.GRIP: np.zeros(1, np.float32), keys.TASK: task,
                            getattr(keys, 'DESCRIPTOR', 'descriptor'): environment}
            start = time.monotonic()
            actions = session.infer(observation)
            seconds = time.monotonic() - start
        model = 'FLUX' if len(actions) == FLUX_CHUNK else 'MolmoBot'
        ok = model == expected
        print(f'{"ok  " if ok else "FAIL"} {name:33s} {model:9s} {len(actions):2d} actions in {seconds:.2f} s')
    except Exception as error:  # noqa: BLE001 - report it and go on with the next case
        ok = False
        print(f'FAIL {name:33s} {type(error).__name__}: {error}')
    finally:
        session.close()
    failed += not ok
print('All requests were answered by the right model.' if not failed else f'{failed} of {len(CASES)} failed.')
raise SystemExit(bool(failed))
