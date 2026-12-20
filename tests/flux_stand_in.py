"""A stand-in for BFL's FLUX backend that misbehaves on a plan, for the router's FLUX client tests.

Usage
  python flux_stand_in.py <log> <plan> -P backend.py --checkpoint <checkpoint> --port <port> ...

`plan` is a comma-separated list of what to do with each request, counted from 0 across all connections (request 0
is the router's warm-up call); requests past the end are served:
- `serve`: answer a chunk whose values encode the request number (`CHUNK + n`);
- `hang`: wait `HANG_S`, then try to answer (the client has usually given up and closed by then);
- `block`: as `hang`, and meanwhile no connection gets its announcement, as BFL's server, whose asyncio loop runs
  the inference and so answers no handshake while one runs;
- `close`: send BFL's text refusal and close the connection;
- `exit`: exit the process without answering.

The log gets one JSON object per line: the arguments and pid, then `{"request": n, "action": ...}` per request and
`{"connection": k}` per connection.
"""

import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
from positronic_model_server.serialization import deserialize, serialize
from websockets.sync.server import ServerConnection, serve

CHUNK = np.arange(32 * 8, dtype=np.float32).reshape(32, 8) / 1000
REFUSAL = 'Traceback (most recent call last): the policy refused the request'
HANG_S = 3.0


def main() -> None:
    log_token, plan_token, *argv = sys.argv[1:]
    log_path = Path(log_token)
    plan = [p for p in plan_token.split(',') if p]
    lock = threading.Lock()
    counters = {'request': 0, 'connection': 0}
    free = threading.Event()  # cleared while a `block` request runs
    free.set()

    def record(entry) -> None:
        with lock, log_path.open('a') as log:
            log.write(json.dumps(entry) + '\n')

    def take(name: str) -> int:
        with lock:
            n = counters[name]
            counters[name] += 1
            return n

    def handle(connection: ServerConnection) -> None:
        record({'connection': take('connection')})
        free.wait()
        try:
            connection.send(serialize({}))
        except Exception:
            return
        for message in connection:
            deserialize(message)
            n = take('request')
            action = plan[n] if n < len(plan) else 'serve'
            record({'request': n, 'action': action})
            if action == 'exit':
                os._exit(3)
            if action == 'close':
                connection.send(REFUSAL)
                connection.close(1011)
                return
            if action == 'hang':
                time.sleep(HANG_S)
            if action == 'block':
                free.clear()
                time.sleep(HANG_S)
                free.set()
            try:
                connection.send(serialize({'action': CHUNK + n}))
            except Exception:
                return

    record({'argv': argv, 'pid': os.getpid()})
    port = int(argv[argv.index('--port') + 1])
    with serve(handle, '127.0.0.1', port, compression=None, max_size=None) as backend:
        backend.serve_forever()


if __name__ == '__main__':
    main()
