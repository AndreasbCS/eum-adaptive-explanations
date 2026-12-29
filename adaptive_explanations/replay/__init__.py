"""Public replay API, including the original module-level exports."""
from importlib import import_module as _import_module


def __getattr__(name):
    module = _import_module(".verification", __name__)
    if name == "__all__":
        return [key for key in vars(module) if not key.startswith("_")]
    return getattr(module, name)


def __dir__():
    return sorted(set(globals()) | set(dir(_import_module(".verification", __name__))))
