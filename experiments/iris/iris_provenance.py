"""Recognize audited layout transitions without rewriting saved manifests."""
from hashlib import sha256
import json
from pathlib import Path
import warnings

_TRANSITIONS = Path(__file__).resolve().parents[2] / "configs/compatibility/iris_launchers.json"


def source_digest(sources):
    """Digest every filename and content hash in a source map, in stable order."""
    return sha256(json.dumps(sources, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _generations(recorded, current):
    """Match both ends of a transition and return possible source generations."""
    if not isinstance(recorded, dict) or not isinstance(current, dict):
        return set()
    if not _TRANSITIONS.is_file():
        return set()
    transitions = json.loads(_TRANSITIONS.read_text(encoding="utf-8"))
    pair = {"previous": source_digest(recorded), "current": source_digest(current)}
    return {name.partition("/")[0] for name, value in transitions.items() if value == pair}


def compatible_sources(recorded, current):
    return recorded == current or bool(_generations(recorded, current))


def compatible_provenance(recorded, current):
    """Allow only the pinned previous-to-current direction. Runtime fields stay exact."""
    if recorded == current:
        return True

    generations = None

    def matches(old, new):
        nonlocal generations
        if not isinstance(old, dict) or not isinstance(new, dict) or old.keys() != new.keys():
            return False
        for key, value in new.items():
            if key == "base":
                if not matches(old[key], value):
                    return False
            elif key in ("source_sha256", "study_source_sha256", "extension"):
                # A study extension may be unchanged. It must still be
                # explicitly pinned for the same generation as its base.
                candidates = _generations(old[key], value)
                generations = candidates if generations is None else generations & candidates
                if not generations:
                    return False
            elif old[key] != value:
                return False
        return True

    if not matches(recorded, current):
        return False
    warnings.warn("Verified the previous launcher layout. Keeping original run provenance.",
                  UserWarning, stacklevel=2)
    return True
