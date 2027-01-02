"""Test isolation + heavy-dep import stand-ins.

Isolation must run before any test module imports config/database/
app, so it lives in both conftest.py (pytest loads it before
collection) and tests/__init__.py (unittest package import). First
caller wins; explicit Z2YY_DATABASE_FILE / Z2YY_STORAGE_DIR are
respected. Without this, suites log in with seeded default
credentials against the real local ftc_ml.db and fail (401 /
must_change_password) as soon as the real admin password differs.

Stand-ins: torch/skimage/webview are stubbed ONLY when the real
package is missing, and only enough for import + CPU-device
selection. They never stand in for model inference; suites that
need real inference still require the real packages.
"""
import importlib.abc
import importlib.machinery
import os
import sys
import tempfile
import types


def _isolate():
    if os.environ.get('Z2YY_DATABASE_FILE') and os.environ.get('Z2YY_STORAGE_DIR'):
        return
    root = tempfile.mkdtemp(prefix='z2yy_test_env_')
    os.environ.setdefault('Z2YY_DATABASE_FILE', os.path.join(root, 'ftc_ml.db'))
    os.environ.setdefault('Z2YY_STORAGE_DIR', os.path.join(root, 'local_storage'))


def _stub_missing_heavy_deps():
    roots = ('torch', 'torchvision', 'skimage', 'webview')
    missing = []
    for name in roots:
        if name in sys.modules:
            continue
        try:
            __import__(name)
        except ImportError:
            missing.append(name)
    if not missing:
        return

    class _Stub(types.ModuleType):
        __path__ = []

        def __getattr__(self, key):
            if key.startswith('__'):
                raise AttributeError(key)
            value = _Stub(self.__name__ + '.' + key)
            setattr(self, key, value)
            return value

        def __call__(self, *args, **kwargs):
            return _Stub(self.__name__)

    class _Finder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path=None, target=None):
            if name.split('.')[0] in roots:
                return importlib.machinery.ModuleSpec(name, self, is_package=True)
            return None

        def create_module(self, spec):
            return _Stub(spec.name)

        def exec_module(self, module):
            pass

    sys.meta_path.insert(0, _Finder())
    if 'torch' in missing:
        torch = _Stub('torch')
        torch.cuda = types.SimpleNamespace(
            is_available=lambda: False, device_count=lambda: 0,
            get_device_name=lambda i=0: 'stub',
            empty_cache=lambda: None)
        torch.device = lambda name='cpu': types.SimpleNamespace(type='cpu')
        sys.modules['torch'] = torch


_isolate()
_stub_missing_heavy_deps()
