# Changes to FLUX's serving code

We use FLUX 3 Action's weights as published. These changes touch only how the model is served. They apply to
[black-forest-labs/flux-action](https://github.com/black-forest-labs/flux-action) at `e2dd1d8d` and to
[Positronic](https://github.com/Positronic-Robotics/positronic) at `e625d514`, both Apache-2.0.

| # | File | Change | Why |
|---|---|---|---|
| 1 | `flux-action.patch` → `policy.py` | `FLUX3_TE_CPU=1` keeps the text encoder on the CPU | It leaves room for a second model on a 24 GB GPU |
| 2 | `flux-action.patch` → `transformer_inf_fp8r.py` | The `torch.compile` mode is read from the environment | The default mode hung on our NVIDIA driver (535) |
| 3 | `flux-action.patch` → `policy.py`, with the new `ctx_cache.py` | When the caption cache is full, drop the least recently used captions | Upstream clears the whole cache, so every running task waits while its caption is encoded again |
| 4 | `positronic-flux-backend.patch` | `FLUX3_KEEP_TE_OFFLOAD=1` stops the backend from moving the encoder back to the GPU | Without it, change 1 has no effect |

With the variables unset, the code behaves as upstream.
