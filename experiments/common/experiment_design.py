"""Versioned, declarative designs for deterministic computational experiments.

No executable callbacks or imported names are accepted from a configuration.
Every treatment is fully resolved before a run and has a content-derived ID.
"""
from dataclasses import asdict, dataclass, fields
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from math import prod

from adaptive_explanations.core.eum import OBSERVATION_MODELS
from adaptive_explanations.scenarios.registry import available_scenarios

SCHEMA_VERSION = 1
MAX_TRIALS = 256
CONDITIONS = ("fixed", "eum", "quality", "full", "manuscript")
PROFILES = ("positive", "negative_then_positive", "persistent_negative",
            "alternating", "uncertain_then_positive", "positive_then_negative")
ORDERS = ("declared", "reverse")
SCORES = ("base_k", "base_u", "base_n", "weight_request", "weight_positive",
          "weight_negative", "weight_demonstrate")


def canonical_json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


def digest(value):
    return sha256(canonical_json(value).encode("utf-8")).hexdigest()


def rational(value, name, *, positive=False):
    if type(value) not in (str, int, float):
        raise ValueError(f"{name} must be a decimal or rational number.")
    try:
        x = Fraction(str(value))
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"Invalid {name}: {value!r}") from exc
    if not 0 <= x <= 1 or (positive and x == 0):
        raise ValueError(f"{name} outside its permitted interval.")
    return str(x)


@dataclass(frozen=True)
class TrialConfig:
    scenario: str = "synthetic_machine@1"
    condition: str = "full"
    observation_model: str = "pen_nep"
    profile: str = "positive"
    topic_order: str = "declared"
    budget: int = 24
    threshold: str = "4/5"
    max_attempts: int = 2
    base_k: str = "2/5"
    base_u: str = "1/5"
    base_n: str = "1/2"
    weight_request: str = "4/5"
    weight_positive: str = "3/5"
    weight_negative: str = "3/5"
    weight_demonstrate: str = "3/5"
    xai_backend: str = "exact"
    qbaf_backend: str = "reference"

    def __post_init__(self):
        scenarios = tuple(f"{r.id}@{r.version}" for r in available_scenarios())
        for name, options in (
            ("scenario", scenarios), ("condition", CONDITIONS),
            ("observation_model", OBSERVATION_MODELS), ("profile", PROFILES),
            ("topic_order", ORDERS), ("xai_backend", ("exact", "shap")),
            ("qbaf_backend", ("reference", "qbaf-py")),
        ):
            val = getattr(self, name)
            if not isinstance(val, str) or val not in options:
                raise ValueError(f"Invalid {name}: {val!r}; expected one of {options}.")
        for name, cap in (("budget", 128), ("max_attempts", 128)):
            val = getattr(self, name)
            if type(val) is not int or not 1 <= val <= cap:
                raise ValueError(f"{name} must be an integer in [1,{cap}].")
        for name in (*SCORES, "threshold"):
            object.__setattr__(self, name, rational(getattr(self, name), name,
                                                    positive=name == "threshold"))

    @property
    def scenario_identity(self):
        ident, version = self.scenario.rsplit("@", 1)
        return ident, int(version)

    def as_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Trial configuration must be an object.")
        extra = set(data) - {f.name for f in fields(cls)}
        if extra:
            raise ValueError(f"Unknown configuration fields: {sorted(extra)}")
        return cls(**data)


@dataclass(frozen=True)
class Trial:
    config: TrialConfig
    repetition: int = 1

    def __post_init__(self):
        if not isinstance(self.config, TrialConfig):
            raise ValueError("Expected a validated TrialConfig.")
        if type(self.repetition) is not int or not 1 <= self.repetition <= MAX_TRIALS:
            raise ValueError("Invalid repetition number.")

    @property
    def id(self):
        return digest(self.as_dict())

    def as_dict(self):
        return {"config": self.config.as_dict(), "repetition": self.repetition}

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or set(data) != {"config", "repetition"}:
            raise ValueError("Invalid resolved trial.")
        config = TrialConfig.from_dict(data["config"])
        if canonical_json(config.as_dict()) != canonical_json(data["config"]):
            raise ValueError("Resolved trial must supply every canonical configuration field.")
        return cls(config, data["repetition"])


def expand_plan(plan):
    """Expand a bounded factorial design, rejecting duplicate normalized settings.

    Repetitions are technical reruns, never additional independent users.
    The factor order is canonical, not dependent on JSON key insertion order.
    """
    if not isinstance(plan, dict) or set(plan) != {"schema_version", "defaults", "factors", "repetitions"}:
        raise ValueError("Plan requires schema_version, defaults, factors, repetitions.")
    if type(plan["schema_version"]) is not int or plan["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported experiment plan schema.")
    if not isinstance(plan["defaults"], dict) or not isinstance(plan["factors"], dict):
        raise ValueError("defaults and factors must be objects.")
    defaults = TrialConfig.from_dict(plan["defaults"]).as_dict()
    factors = plan["factors"]
    n = plan["repetitions"]
    if type(n) is not int or not 1 <= n <= MAX_TRIALS:
        raise ValueError("Invalid repetition count.")
    if set(factors) - defaults.keys():
        raise ValueError("Unknown factor names.")
    if any(not isinstance(v, list) or not v for v in factors.values()):
        raise ValueError("Each factor needs a nonempty array of levels.")
    if n * prod(len(v) for v in factors.values()) > MAX_TRIALS:
        raise ValueError(f"Plan exceeds {MAX_TRIALS} trials.")
    keys = sorted(factors)
    trials = []
    seen = set()
    for levels in product(*(factors[k] for k in keys)):
        cfg = TrialConfig.from_dict({**defaults, **dict(zip(keys, levels))})
        token = digest(cfg.as_dict())
        if token in seen:
            raise ValueError("Duplicate treatment after rational normalization.")
        seen.add(token)
        trials.extend(Trial(cfg, r) for r in range(1, n + 1))
    return tuple(trials)
