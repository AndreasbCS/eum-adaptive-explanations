"""Small, model-independent boundary for numeric tabular classification.

It wraps an already fitted classifier: training, data preprocessing, XAI
algorithm selection and serialization are deliberately outside this boundary.
Output is the declared class probability, never an implicit log-odds score.
"""
from dataclasses import dataclass, field
from math import isfinite, isclose
from numbers import Real
from typing import Any, Callable, Protocol, Sequence


class ProbabilityClassifier(Protocol):
    classes_: Sequence[Any]
    def predict_proba(self, X): ...


def _rows_as_lists(rows):
    return [list(row) for row in rows]


@dataclass(frozen=True)
class TabularPredictionTask:
    model: ProbabilityClassifier = field(repr=False, compare=False)
    feature_names: tuple[str, ...]
    target_class: Any
    instance: tuple[Real, ...]
    background: tuple[tuple[Real, ...], ...]
    # Explicit transformation e.g. for a fitted model requiring a DataFrame.
    # No automatic preprocessing, column guessing, or model fitting occurs here.
    encode_rows: Callable = field(default=_rows_as_lists, repr=False, compare=False)
    _class_index: int = field(init=False, repr=False)
    _classes: tuple = field(init=False, repr=False)

    def __post_init__(self):
        names = tuple(self.feature_names)
        if not names or any(not isinstance(n,str) or not n.strip() for n in names) or len(set(names)) != len(names):
            raise ValueError('Feature names must be nonempty and unique in model-input order.')
        object.__setattr__(self,'feature_names',names)
        if not callable(getattr(self.model,'predict_proba',None)) or not callable(self.encode_rows):
            raise ValueError('Supply a fitted probability classifier and an input encoder.')
        if not hasattr(self.model,'classes_'):
            raise ValueError('Classifier must declare its fitted classes_.')
        classes = tuple(self.model.classes_)
        hits = [i for i,c in enumerate(classes) if c == self.target_class]
        if len(classes) < 2 or len(hits) != 1 or len(set(classes)) != len(classes):
            raise ValueError('Target class must match exactly one declared class.')
        if hasattr(self.model,'n_features_in_') and self.model.n_features_in_ != len(names):
            raise ValueError('Feature count differs from the fitted model.')
        if hasattr(self.model,'feature_names_in_') and tuple(self.model.feature_names_in_) != names:
            raise ValueError('Feature order differs from the fitted model.')
        object.__setattr__(self,'_classes',classes)
        object.__setattr__(self,'_class_index',hits[0])
        object.__setattr__(self,'instance',self.validate_row(self.instance))
        bg = tuple(self.validate_row(row) for row in self.background)
        if not bg:
            raise ValueError('A finite, nonempty reference background is required.')
        object.__setattr__(self,'background',bg)

    @property
    def output_space(self):
        return 'probability'

    def validate_row(self, row):
        values = tuple(row)
        if len(values) != len(self.feature_names) or any(isinstance(v,bool) or not isinstance(v,Real) or not isfinite(float(v)) for v in values):
            raise ValueError('Expected one finite numeric value per feature, in declared order.')
        return values

    def predict(self, row):
        """Probability of the selected class for one input; fail closed on invalid output."""
        row = self.validate_row(row)
        if tuple(self.model.classes_) != self._classes:
            raise ValueError('Fitted classifier class order changed after task construction.')
        predictions = self.model.predict_proba(self.encode_rows((row,)))
        try:
            if len(predictions) != 1 or len(predictions[0]) != len(self._classes):
                raise ValueError('Expected one probability distribution over the declared classes.')
            if any(isinstance(v,bool) or not isinstance(v,Real) for v in predictions[0]):
                raise ValueError('Probabilities must be numeric.')
            values = tuple(float(v) for v in predictions[0])
        except (TypeError,IndexError) as exc:
            raise ValueError('Expected a two-dimensional probability output.') from exc
        if any(not isfinite(v) or not 0 <= v <= 1 for v in values) or not isclose(sum(values),1.0,abs_tol=1e-8,rel_tol=0):
            raise ValueError('Classifier did not return a valid probability distribution.')
        return values[self._class_index]
