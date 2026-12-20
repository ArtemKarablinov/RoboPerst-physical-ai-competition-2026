"""Make Ai2's MolmoBot `olmo` package importable inside the Positronic serving image.

`olmo` imports a few packages at module load that inference never uses (video decoding, HF datasets, cloud
storage clients). The serving image does not ship them, so `install()` puts small stand-ins in `sys.modules`
for the ones that are missing. Packages that are installed are never replaced, unless `force` is set; that is
only for testing the stand-ins on a machine that has the real packages.

Paths:
- `MOLMOBOT_SRC`: the `MolmoBot/MolmoBot` checkout that holds `olmo/`. It goes first on `sys.path`.
- `MOLMOBOT_DEPS`: an optional directory of pure-Python packages (for example omegaconf 2.3.0). It goes last
  on `sys.path`, so the image's own packages win.
"""

import importlib.util
import os
import sys
import types
from pathlib import Path

_installed = False


class _NoOp:
    """Callable namespace: any attribute is another `_NoOp`, and calling it returns `None`."""

    def __getattr__(self, name):
        if name.startswith('__'):
            raise AttributeError(name)
        return _NoOp()

    def __call__(self, *args, **kwargs):
        return None


def _module_getattr(name: str):
    """Module-level `__getattr__` for stand-ins. Dunder lookups (`__file__`, `__spec__`) must fail, since
    `inspect` and `importlib` probe every module in `sys.modules` for them."""
    if name.startswith('__'):
        raise AttributeError(name)
    return _NoOp()


def _missing(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is None
    except (ImportError, ValueError):
        return True


def _stub_decord() -> types.ModuleType:
    mod = types.ModuleType('decord')

    class VideoReader:
        def __init__(self, *args, **kwargs):
            raise RuntimeError('decord is stubbed in this image: MolmoBot serving does not decode video')

    mod.VideoReader = VideoReader
    mod.cpu = _NoOp()
    mod.gpu = _NoOp()
    mod.logging = _NoOp()
    mod.bridge = _NoOp()
    mod.__getattr__ = _module_getattr
    return mod


def _stub_datasets() -> types.ModuleType:
    mod = types.ModuleType('datasets')
    mod.disable_progress_bar = lambda: None
    mod.enable_progress_bar = lambda: None
    mod.__getattr__ = _module_getattr
    return mod


def _stub_cached_path() -> dict[str, types.ModuleType]:
    """`olmo.io` imports `cached_path` and its scheme clients, and reads `S3Client.recoverable_errors` in a
    class body. Serving reads local files only."""

    def cached_path(path, *args, **kwargs):
        p = Path(str(path))
        if not p.exists():
            raise FileNotFoundError(f'{path} (cached_path is stubbed: local files only)')
        return p

    class SchemeClient:
        recoverable_errors: tuple = (OSError,)
        scheme = ''

        def __init__(self, resource: str):
            self.resource = resource

    class S3Client(SchemeClient):
        scheme = 's3'

    class GsClient(SchemeClient):
        scheme = 'gs'

    class HfClient(SchemeClient):
        scheme = 'hf'

    root = types.ModuleType('cached_path')
    root.cached_path = cached_path
    root.add_scheme_client = lambda client: None
    root.__getattr__ = _module_getattr
    root.__path__ = []  # mark as a package so submodules resolve
    schemes = types.ModuleType('cached_path.schemes')
    schemes.SchemeClient = SchemeClient
    schemes.S3Client = S3Client
    schemes.GsClient = GsClient
    schemes.HfClient = HfClient
    schemes.add_scheme_client = root.add_scheme_client
    schemes.__getattr__ = _module_getattr
    root.schemes = schemes
    return {'cached_path': root, 'cached_path.schemes': schemes}


def install(molmobot_src: str | os.PathLike | None = None, deps_dir: str | os.PathLike | None = None,
            force: bool | None = None) -> list[str]:
    """Set up `sys.path` and stand-in modules. Returns the names of the modules it stubbed."""
    global _installed
    if force is None:
        force = os.environ.get('MOLMOBOT_FORCE_SHIMS', '') == '1'

    src = molmobot_src or os.environ.get('MOLMOBOT_SRC')
    if src and str(src) not in sys.path:
        sys.path.insert(0, str(src))
    deps = deps_dir or os.environ.get('MOLMOBOT_DEPS')
    if deps and str(deps) not in sys.path:
        sys.path.append(str(deps))

    stubbed: list[str] = []
    if _installed:
        return stubbed
    if force or _missing('decord'):
        sys.modules['decord'] = _stub_decord()
        stubbed.append('decord')
    if force or _missing('datasets'):
        sys.modules['datasets'] = _stub_datasets()
        stubbed.append('datasets')
    if force or _missing('cached_path'):
        sys.modules.update(_stub_cached_path())
        stubbed.append('cached_path')
    _installed = True
    return stubbed
