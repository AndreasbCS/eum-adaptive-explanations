"""Lazy aliases for imports from releases with a flat package layout."""
from importlib import import_module
from importlib.util import spec_from_loader
import sys

from .modules import MODULES


class _LegacyImports:
    """Resolve only known legacy module names, after normal import resolution."""

    _targets = {"adaptive_explanations." + key: path for key, path in MODULES.items()
                if key not in {"language", "replay", "web", "xai"}}

    def find_spec(self, fullname, path=None, target=None):
        if fullname in self._targets:
            # runpy passes the origin to sys.argv[0] for legacy -m commands.
            return spec_from_loader(fullname, self, origin=fullname.rsplit(".", 1)[1] + ".py")
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        # One module object keeps enums, registries and mutable state identical.
        sys.modules[module.__name__] = import_module(self._targets[module.__name__])

    def get_code(self, fullname):
        target = self._targets[fullname]
        return compile(f"import runpy; runpy.run_module({target!r}, run_name='__main__')",
                       f"<alias for {target}>", "exec")


def install_aliases():
    if not any(isinstance(finder, _LegacyImports) for finder in sys.meta_path):
        sys.meta_path.append(_LegacyImports())
