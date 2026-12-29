"""Resolve stable manifest keys and check exact, directional layout migrations."""
import json
from hashlib import sha256
from pathlib import Path

from .modules import MODULES

_ROOT = Path(__file__).resolve().parents[2]
_PINS = Path(__file__).with_name("layout.json")


def source_path(name):
    """The keys in archived manifests predate the package hierarchy."""
    if name.endswith(".py") and name[:-3] in MODULES:
        return _ROOT.joinpath(*MODULES[name[:-3]].split(".")).with_suffix(".py")
    # Scenario implementations and optional historical modules retain their paths.
    return _ROOT / "adaptive_explanations" / name


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def pinned(kind, recorded, current):
    """Accept an entire known source map only against its exact successor."""
    if not _PINS.is_file():
        return False
    expected = json.loads(_PINS.read_text(encoding="utf-8")).get(kind)
    if not expected or expected["current"] != digest(current):
        return False
    # More than one archived release may have identical behaviour.
    previous = expected["previous"]
    return digest(recorded) in (previous if isinstance(previous, list) else [previous])


def study_transition(kind, recorded, current):
    if not isinstance(recorded, dict) or recorded.get("runtime_versions") != current["runtime_versions"]:
        return False
    def sources(record):
        return {key: value for key, value in record.items() if key != "runtime_versions"}
    return pinned(kind, sources(recorded), sources(current))
