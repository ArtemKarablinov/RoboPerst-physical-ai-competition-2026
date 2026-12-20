"""Convert the MolmoBot-DROID float32 checkpoint (model.pt, 20 GB) into bf16 safetensors shards (~10 GB).

Why: the upstream loader `torch.load`s the whole float32 file into CPU RAM (a 20 GB peak) before casting to bf16.
The served model runs in bf16 anyway (`SynthManipMolmoInferenceWrapper(use_bfloat16=True)` casts every
parameter), so storing bf16 loses nothing and lets the server stream shards straight to the GPU.

Memory: the source is memory-mapped, and at most one shard (`--shard-gb`) of bf16 tensors is held at a time.

    python scripts/convert_molmobot_bf16.py checkpoints/MolmoBot-DROID checkpoints/MolmoBot-DROID-bf16 \
        --molmobot-src external/MolmoBot/MolmoBot

With `--molmobot-src`, the converter builds the model on the meta device from `config.yaml` and checks that the
checkpoint has exactly the model's parameter names and shapes.
"""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

INDEX = 'model.safetensors.index.json'


def expected_shapes(config_path: Path, molmobot_src: Path) -> dict[str, tuple[int, ...]]:
    sys.path.insert(0, str(molmobot_src))
    from olmo.models.model_config import BaseModelConfig

    cfg = BaseModelConfig.load(str(config_path), key='model')
    with torch.device('meta'):
        model = cfg.build_model()
    return {k: tuple(v.shape) for k, v in model.state_dict().items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src', type=Path, help='directory with model.pt and config.yaml')
    ap.add_argument('dst', type=Path)
    ap.add_argument('--shard-gb', type=float, default=2.0)
    ap.add_argument('--molmobot-src', type=Path, help='MolmoBot/MolmoBot checkout, to check names and shapes')
    args = ap.parse_args()

    args.dst.mkdir(parents=True, exist_ok=True)
    state = torch.load(args.src / 'model.pt', map_location='cpu', mmap=True, weights_only=True)
    print(f'{len(state)} tensors in the source', flush=True)

    if args.molmobot_src is not None:
        want = expected_shapes(args.src / 'config.yaml', args.molmobot_src)
        have = {k: tuple(v.shape) for k, v in state.items()}
        missing, extra = sorted(want.keys() - have.keys()), sorted(have.keys() - want.keys())
        bad = sorted(k for k in want.keys() & have.keys() if want[k] != have[k])
        if missing or extra or bad:
            raise SystemExit(f'checkpoint mismatch: missing {missing[:5]}, extra {extra[:5]}, shape {bad[:5]}')
        print('names and shapes match the model built from config.yaml', flush=True)

    limit = int(args.shard_gb * 1e9)
    shards: list[dict[str, torch.Tensor]] = [{}]
    size = 0
    for name in state:  # file order keeps reads mostly sequential
        nbytes = state[name].numel() * 2
        if shards[-1] and size + nbytes > limit:
            shards.append({})
            size = 0
        shards[-1][name] = None  # placeholder: tensors are cast when their shard is written
        size += nbytes

    weight_map, total = {}, 0
    for i, names in enumerate(shards):
        fname = f'model-{i + 1:05d}-of-{len(shards):05d}.safetensors'
        tensors = {}
        for name in names:
            t = state[name]
            if not t.is_floating_point():
                raise SystemExit(f'{name} is {t.dtype}; this converter only casts floating tensors')
            tensors[name] = t.to(torch.bfloat16).contiguous()
            weight_map[name] = fname
        save_file(tensors, args.dst / fname, metadata={'format': 'pt'})
        total += sum(t.numel() * 2 for t in tensors.values())
        print(f'wrote {fname}: {len(tensors)} tensors', flush=True)
        del tensors

    (args.dst / INDEX).write_text(json.dumps({'metadata': {'total_size': total}, 'weight_map': weight_map}, indent=1))
    shutil.copy2(args.src / 'config.yaml', args.dst / 'config.yaml')

    sums = {}
    for f in sorted(args.dst.iterdir()):
        if f.is_file() and f.name != 'SHA256SUMS':
            h = hashlib.sha256()
            with f.open('rb') as fh:
                for block in iter(lambda: fh.read(1 << 24), b''):
                    h.update(block)
            sums[f.name] = h.hexdigest()
    (args.dst / 'SHA256SUMS').write_text(''.join(f'{v}  {k}\n' for k, v in sums.items()))
    print(f'done: {len(shards)} shards, {total / 1e9:.2f} GB bf16', flush=True)


if __name__ == '__main__':
    main()
