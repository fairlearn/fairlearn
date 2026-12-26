# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

import re
import sys
from typing import Literal
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from fairlearn.adversarial import (
    AdversarialFairnessClassifier,
    AdversarialFairnessRegressor,
)
from fairlearn.adversarial._adversarial_mitigation import _AdversarialFairness
from fairlearn.adversarial._constants import _X_NOT_2D
from test._sklearn_compat import parametrize_with_checks

from .helper import (
    BCE,
    CCE,
    MSE,
    Bin1d,
    Bin2d,
    Cont2d,
    KeywordToClass,
    cols,
    generate_data_combinations,
    get_backend_patches,
    get_instance,
    get_instance_with_context,
)

BackendType = Literal["torch", "tensorflow"]


@pytest.fixture(scope="function")
def fake_backend_env(request: pytest.FixtureRequest):
    """Patch sys.modules depending on the backend."""

    backend = request.param

    with patch.dict(sys.modules, get_backend_patches(backend)):
        yield backend


@pytest.mark.parametrize("fake_backend_env", ["torch", "tensorflow"], indirect=True)
def test_regressor_fit_does_not_expose_classes(fake_backend_env):
    mitigator = get_instance(cls=AdversarialFairnessRegressor, fake_mixin=True)
    mitigator.fit(Bin2d, Cont2d[:, 0], sensitive_features=Bin1d)
    assert not hasattr(mitigator, "classes_")


@pytest.mark.parametrize("fake_backend_env", ["torch", "tensorflow"], indirect=True)
@pytest.mark.parametrize("classes", [None, [0, 1]])
def test_regressor_partial_fit_does_not_expose_classes(fake_backend_env, classes):
    mitigator = get_instance(cls=AdversarialFairnessRegressor, fake_mixin=True)
    for _ in range(2):
        mitigator.partial_fit(Bin2d, Cont2d[:, 0], classes=classes, sensitive_features=Bin1d)
        assert not hasattr(mitigator, "classes_")


@pytest.mark.parametrize("fake_backend_env", ["torch", "tensorflow"], indirect=True)
@pytest.mark.parametrize("cls", [AdversarialFairnessClassifier, AdversarialFairnessRegressor])
@pytest.mark.parametrize("early_stop", [False, True])
def test_callback_positive_label(fake_backend_env, cls, early_stop):
    y = Bin1d if cls is AdversarialFairnessClassifier else Cont2d[:, 0]
    expected_pos_label = np.unique(y)[1] if cls is AdversarialFairnessClassifier else None
    steps = []

    def callback(estimator, step, X, y, z, pos_label):
        assert estimator is mitigator
        np.testing.assert_array_equal(X, Bin2d)
        np.testing.assert_array_equal(y, targets)
        np.testing.assert_array_equal(z, Bin1d)
        assert pos_label == expected_pos_label
        steps.append(step)
        return early_stop

    targets = y
    mitigator = get_instance(
        cls=cls,
        fake_backend=fake_backend_env,
        fake_mixin=True,
        callbacks=callback,
        epochs=3,
        batch_size=-1,
    )
    mitigator.fit(Bin2d, y, sensitive_features=Bin1d)
    assert steps == ([1] if early_stop else [1, 2, 3])
    assert mitigator.n_iter_ == len(steps)
    assert hasattr(mitigator, "classes_") == (cls is AdversarialFairnessClassifier)


@pytest.mark.parametrize("fake_backend_env", ["torch", "tensorflow"], indirect=True)
def test_regressor_partial_fit_validates_feature_count(fake_backend_env):
    mitigator = get_instance(cls=AdversarialFairnessRegressor, fake_mixin=True)
    mitigator.fit(Bin2d, Cont2d[:, 0], sensitive_features=Bin1d)
    with pytest.raises(ValueError, match="features"):
        mitigator.partial_fit(Bin2d[:, :1], Cont2d[:, 0], sensitive_features=Bin1d)


@pytest.mark.parametrize("fake_backend_env", ["torch", "tensorflow"], indirect=True)
@pytest.mark.parametrize(
    "y",
    [
        np.array([1, 2] * 4),
        np.array([0, 1] * 4),
        np.array([1, 2, 3, 1, 2, 3, 1, 2]),
        np.array([1] * 8),
    ],
)
def test_regressor_uses_mse_loss_for_non_continuous_y(fake_backend_env, y):
    X = Bin2d[: len(y)]
    A = Bin1d[: len(y)]
    mitigator = get_instance(
        cls=AdversarialFairnessRegressor,
        fake_backend=fake_backend_env,
        fake_training=True,
        predictor_model=[10, "ReLU"],
        adversary_model=[3, "ReLU"],
    )
    mitigator.fit(X, y, sensitive_features=A)

    assert mitigator.predictor_loss_ == "continuous"
    assert isinstance(mitigator.backendEngine_.predictor_loss, MSE)
    layers = mitigator.backendEngine_.predictor_model.layers_
    if hasattr(layers, "layers"):
        layers = layers.layers
    assert not callable(layers[-1])

    raw_pred = np.array([[0.2], [1.7], [2.4]])
    with patch.object(mitigator.backendEngine_, "evaluate", return_value=raw_pred):
        np.testing.assert_array_equal(mitigator.predict(X[:3]), raw_pred.ravel())


@pytest.mark.parametrize("fake_backend_env", ["torch", "tensorflow"], indirect=True)
@pytest.mark.parametrize(
    "y",
    [
        np.array([1, 2] * 4),
        np.array([1, 2, 3, 1, 2, 3, 1, 2]),
        np.array([1] * 8),
    ],
)
def test_regressor_partial_fit_uses_mse_loss_for_non_continuous_y(fake_backend_env, y):
    X = Bin2d[: len(y)]
    A = Bin1d[: len(y)]
    mitigator = get_instance(
        cls=AdversarialFairnessRegressor,
        fake_backend=fake_backend_env,
        fake_training=True,
        predictor_model=[10, "ReLU"],
        adversary_model=[3, "ReLU"],
    )
    mitigator.partial_fit(X, y, sensitive_features=A)

    assert mitigator.predictor_loss_ == "continuous"
    assert isinstance(mitigator.backendEngine_.predictor_loss, MSE)
    raw_pred = np.array([[0.2], [1.7], [2.4]])
    with patch.object(mitigator.backendEngine_, "evaluate", return_value=raw_pred):
        np.testing.assert_array_equal(mitigator.predict(X[:3]), raw_pred.ravel())


@pytest.mark.parametrize("fake_backend_env", ["torch", "tensorflow"], indirect=True)
@pytest.mark.parametrize(
    "y, expected_target_type, expected_loss_cls",
    [
        (np.array([0, 1] * 4), "binary", BCE),
        (np.array([0, 1, 2, 0, 1, 2, 0, 1]), "multiclass", CCE),
    ],
)
def test_classifier_loss_selection_unaffected(
    fake_backend_env, y, expected_target_type, expected_loss_cls
):
    X = Bin2d[: len(y)]
    A = Bin1d[: len(y)]
    mitigator = get_instance(
        cls=AdversarialFairnessClassifier,
        fake_backend=fake_backend_env,
        fake_training=True,
        predictor_model=[10, "ReLU"],
        adversary_model=[3, "ReLU"],
    )
    mitigator.fit(X, y, sensitive_features=A)

    assert mitigator.predictor_loss_ == expected_target_type
    assert isinstance(mitigator.backendEngine_.predictor_loss, expected_loss_cls)


@pytest.mark.parametrize("fake_backend_env", ["torch", "tensorflow"], indirect=True)
def test_model_init(fake_backend_env):
    """Test model init from list."""

    X, Y, Z = Bin2d, Bin1d, Bin1d
    mitigator = get_instance(
        fake_backend=fake_backend_env,
        fake_mixin=False,
        fake_training=True,
        predictor_model=[
            10,
            "Sigmoid",
            "Softmax",
            "ReLU",
            "Leaky_ReLU",
            "Tanh",
            "GELU",
            "ELU",
            "SELU",
        ],
    )
    mitigator.fit(X, Y, sensitive_features=Z)
    layers = mitigator.backendEngine_.predictor_model.layers_
    if hasattr(layers, "layers"):
        layers = layers.layers
    assert not hasattr(layers[0], "a") or layers[0].a == cols
    assert layers[0].b == 10
    assert layers[1].__name__.lower() == "sigmoid"
    assert layers[2].__name__.lower() == "softmax"
    assert layers[3].__name__.lower() == "relu"
    assert layers[4].__name__.replace("_", "").lower() == "leakyrelu"
    assert layers[5].__name__.lower() == "tanh"
    assert layers[6].__name__.lower() == "gelu"
    assert layers[7].__name__.lower() == "elu"
    assert layers[8].__name__.lower() == "selu"
    for activation in layers[1:9]:
        assert callable(activation)
    assert not hasattr(layers[0], "a") or layers[9].a == 10
    assert layers[9].b == 1
    assert layers[10].__name__.lower() == "sigmoid"
    assert len(layers) == 11


@pytest.mark.parametrize("fake_backend_env", ["torch"], indirect=True)
def test_model_init_unknown_pytorch_activation(fake_backend_env):
    """Test unknown activation string raises ValueError for PyTorch backend."""
    X, Y, Z = Bin2d, Bin1d, Bin1d
    mitigator = get_instance(
        fake_backend=fake_backend_env,
        fake_mixin=False,
        fake_training=True,
        predictor_model=[10, "NotAnActivation"],
    )
    with pytest.raises(ValueError, match="NotAnActivation"):
        mitigator.fit(X, Y, sensitive_features=Z)


@pytest.mark.parametrize("fake_backend_env", ["torch", "tensorflow"], indirect=True)
def test_model_params(fake_backend_env):
    """Test training params."""
    X, Y, Z = Bin2d, Bin1d, Bin1d
    mitigator = get_instance(
        fake_backend=fake_backend_env,
        fake_mixin=False,
        fake_training=True,
        predictor_model=[10, "ReLU"],
        adversary_model=[3, "ReLU"],
        warm_start=True,
        shuffle=True,
        learning_rate=0.1,
        epochs=3,
        batch_size=3,
        max_iter=10,
        random_state=1,
        progress_updates=0.0000001,
        callbacks=[lambda *args, **kwargs: False, lambda *args, **kwargs: False],
    )
    mitigator.fit(X, Y, sensitive_features=Z)


@pytest.mark.parametrize("fake_backend_env", ["torch", "tensorflow"], indirect=True)
def test_model_early_stop(fake_backend_env):
    """Test training params."""
    X, Y, Z = Bin2d, Bin1d, Bin1d
    mitigator = get_instance(
        fake_backend=fake_backend_env,
        fake_mixin=False,
        fake_training=True,
        predictor_model=[10, "ReLU"],
        adversary_model=[3, "ReLU"],
        warm_start=True,
        shuffle=True,
        learning_rate=0.1,
        epochs=3,
        batch_size=3,
        max_iter=10,
        random_state=1,
        progress_updates=0.0000001,
        callbacks=lambda callback_obj, step, *args, **kwargs: step > 5,
    )
    mitigator.fit(X, Y, sensitive_features=Z)
    assert mitigator.n_iter_ == 6


@pytest.mark.parametrize("fake_backend_env", ["torch"], indirect=True)
def test_model_equalized_odds_model_setup(fake_backend_env):
    """Test model initialization with equalized_odds."""
    X, Y, Z = Bin2d, Bin1d, Bin1d
    mitigator = get_instance(
        fake_backend=fake_backend_env,
        fake_mixin=False,
        fake_training=True,
        predictor_model=[10, "ReLU"],
        adversary_model=[3, "ReLU"],
        constraints="equalized_odds",
    )
    mitigator.fit(X, Y, sensitive_features=Z)
    assert mitigator.backendEngine_.adversary_model.layers_.layers[0].a == 2


@pytest.mark.parametrize("fake_backend_env", ["torch"], indirect=True)
def test_model_kw_error_constraint(fake_backend_env):
    """Test kw error."""
    with pytest.raises(ValueError):
        X, Y, Z = Bin2d, Bin1d, Bin1d
        mitigator = get_instance(
            fake_backend=fake_backend_env,
            fake_mixin=False,
            fake_training=True,
            predictor_model=[10, "ReLU"],
            adversary_model=[3, "ReLU"],
            constraints="hihi",
        )
        mitigator.fit(X, Y, sensitive_features=Z)


@pytest.mark.parametrize("fake_backend_env", ["torch"], indirect=True)
def test_model_kw_error_ints(fake_backend_env):
    """Test kw error."""
    with pytest.raises(ValueError):
        X, Y, Z = Bin2d, Bin1d, Bin1d
        mitigator = get_instance(
            fake_backend=fake_backend_env,
            fake_mixin=False,
            fake_training=True,
            predictor_model=[10, "ReLU"],
            adversary_model=[3, "ReLU"],
            batch_size=-0.5,
            max_iter=-0.1,
        )
        mitigator.fit(X, Y, sensitive_features=Z)


@pytest.mark.parametrize("fake_backend_env", ["torch"], indirect=True)
def test_model_kw_error_bools(fake_backend_env):
    """Test kw error."""
    with pytest.raises(ValueError):
        X, Y, Z = Bin2d, Bin1d, Bin1d
        mitigator = get_instance(
            fake_backend=fake_backend_env,
            fake_mixin=False,
            fake_training=True,
            predictor_model=[10, "ReLU"],
            adversary_model=[3, "ReLU"],
            shuffle="true",
        )
        mitigator.fit(X, Y, sensitive_features=Z)


@pytest.mark.parametrize("fake_backend_env", ["torch"], indirect=True)
def test_model_kw_error_callback(fake_backend_env):
    """Test kw error."""
    with pytest.raises(ValueError):
        X, Y, Z = Bin2d, Bin1d, Bin1d
        mitigator = get_instance(
            fake_backend=fake_backend_env,
            fake_mixin=False,
            fake_training=True,
            predictor_model=[10, "ReLU"],
            adversary_model=[3, "ReLU"],
            callbacks="hi",
        )
        mitigator.fit(X, Y, sensitive_features=Z)


@pytest.mark.parametrize("fake_backend_env", ["torch"], indirect=True)
def test_model_kw_error_callbacks(fake_backend_env):
    """Test kw error."""
    with pytest.raises(ValueError):
        X, Y, Z = Bin2d, Bin1d, Bin1d
        mitigator = get_instance(
            fake_backend=fake_backend_env,
            fake_mixin=False,
            fake_training=True,
            predictor_model=[10, "ReLU"],
            adversary_model=[3, "ReLU"],
            callbacks=[lambda x: x, "bye"],
        )
        mitigator.fit(X, Y, sensitive_features=Z)


@pytest.mark.parametrize("fake_backend_env", ["torch"], indirect=True)
def test_model_kw_error_tf(fake_backend_env):
    """Test kw error."""
    X, Y, Z = Bin2d, Bin1d, Bin1d
    other = get_instance(
        fake_backend="tensorflow",
        fake_mixin=False,
        fake_training=True,
    )

    with pytest.raises(ValueError):
        mitigator = get_instance(
            fake_backend="torch",
            fake_mixin=False,
            fake_training=True,
            predictor_model=other.predictor_model,
            adversary_model=other.predictor_model,
            backend="tensorflow",
        )
        mitigator.fit(X, Y, sensitive_features=Z)


@pytest.mark.parametrize("fake_backend_env", ["tensorflow"], indirect=True)
def test_model_kw_error_torch(fake_backend_env):
    """Test kw error."""
    X, Y, Z = Bin2d, Bin1d, Bin1d
    other = get_instance(
        fake_backend="torch",
        fake_mixin=False,
        fake_training=True,
    )

    with pytest.raises(ValueError):
        mitigator = get_instance(
            fake_backend="tensorflow",
            fake_mixin=False,
            fake_training=True,
            predictor_model=other.predictor_model,
            adversary_model=other.adversary_model,
            backend="torch",
        )
        mitigator.fit(X, Y, sensitive_features=Z)


EXPECTED_FAILED_CHECKS = {
    "AdversarialFairnessClassifier": {
        "check_estimators_pickle": "pickling is not possible.",
        "check_estimators_overwrite_params": "pickling is not possible.",
    },
    "AdversarialFairnessRegressor": {
        "check_estimators_pickle": "pickling is not possible.",
        "check_estimators_overwrite_params": "pickling is not possible.",
    },
}


@pytest.mark.parametrize("fake_backend_env", ["tensorflow"], indirect=True)
@parametrize_with_checks(
    [
        get_instance_with_context(
            AdversarialFairnessClassifier,
            fake_training=True,
            fake_backend="tensorflow",
            fake_mixin=True,
        ),
        get_instance_with_context(
            AdversarialFairnessRegressor,
            fake_training=True,
            fake_backend="tensorflow",
            fake_mixin=True,
        ),
    ],
    expected_failed_checks=lambda x: EXPECTED_FAILED_CHECKS.get(x.__class__.__name__, {}),
)
def test_estimators_with_tensorflow(estimator, check, fake_backend_env):
    """Check the compatibility with scikit-learn API."""
    check(estimator)


@pytest.mark.parametrize("fake_backend_env", ["torch"], indirect=True)
@parametrize_with_checks(
    [
        get_instance(
            _AdversarialFairness,
            fake_backend="torch",
            fake_mixin=True,
        ),
        get_instance(
            AdversarialFairnessClassifier,
            fake_training=True,
            fake_backend="torch",
            fake_mixin=True,
        ),
        get_instance(
            AdversarialFairnessRegressor,
            fake_training=True,
            fake_backend="torch",
            fake_mixin=True,
        ),
    ],
    expected_failed_checks=lambda x: EXPECTED_FAILED_CHECKS.get(x.__class__.__name__, {}),
)
def test_estimators_with_torch(estimator, check, fake_backend_env):
    """Check the compatibility with scikit-learn API."""
    check(estimator)


@pytest.mark.parametrize("fake_backend_env", ["torch"], indirect=True)
def test_fake_models(fake_backend_env):
    """Test various data types and see if it is interpreted correctly."""
    for (X, Y, Z), (_X_type, Y_type, Z_type) in generate_data_combinations():
        mitigator = get_instance(fake_training=True, fake_backend=fake_backend_env)
        mitigator.fit(X, Y, sensitive_features=Z)
        assert isinstance(mitigator.backendEngine_.predictor_loss, KeywordToClass(Y_type))
        assert isinstance(mitigator.backendEngine_.adversary_loss, KeywordToClass(Z_type))


@pytest.mark.parametrize("fake_backend_env", ["torch"], indirect=True)
def test_fake_models_list_inputs(fake_backend_env):
    """Test model with lists as input."""
    for (X, Y, Z), _types in generate_data_combinations():
        mitigator = get_instance(fake_mixin=True)
        mitigator.fit(X.tolist(), Y.tolist(), sensitive_features=Z.tolist())


@pytest.mark.parametrize("fake_backend_env", ["torch"], indirect=True)
def test_fake_models_df_inputs(fake_backend_env):
    """Test model with data frames as input."""
    for (X, Y, Z), _types in generate_data_combinations():
        mitigator = get_instance(fake_mixin=True)
        mitigator.fit(pd.DataFrame(X), pd.Series(Y), sensitive_features=pd.DataFrame(Z))


@pytest.mark.parametrize("fake_backend_env", ["torch", "tensorflow"], indirect=True)
def test_backend_engine_rejects_non_2d_X(fake_backend_env):
    """BackendEngine should raise a clear error instead of silently mis-sizing layers."""
    rng = np.random.default_rng(0)
    X = rng.random((20, 3, 4))
    Y = rng.integers(0, 2, size=20)
    Z = rng.integers(0, 2, size=20)
    mitigator = get_instance(
        fake_backend=fake_backend_env,
        fake_training=True,
        predictor_model=[10, "Sigmoid"],
    )
    with pytest.raises(ValueError, match="two-dimensional"):
        mitigator.fit(X, Y, sensitive_features=Z)


@pytest.mark.parametrize("fake_backend_env", ["torch", "tensorflow"], indirect=True)
@pytest.mark.parametrize(
    "method_name, skip_validation, backend_method, as_list",
    [
        ("predict", False, "evaluate", False),
        ("partial_fit", False, "train_step", False),
        ("partial_fit", True, "train_step", False),
        ("partial_fit", True, "train_step", True),
    ],
)
def test_fitted_model_rejects_non_2d_X(
    fake_backend_env, method_name, skip_validation, backend_method, as_list
):
    X, Y, Z = Bin2d, Bin1d, Bin1d
    X_non_2d = np.repeat(X[:, :, np.newaxis], X.shape[1], axis=2)
    if as_list:
        X_non_2d = X[:, 0].tolist()
    mitigator = get_instance(fake_mixin=True, fake_backend=fake_backend_env)
    mitigator.fit(X, Y, sensitive_features=Z)
    mitigator.skip_validation = skip_validation

    with (
        patch.object(
            mitigator.backendEngine_,
            backend_method,
            side_effect=AssertionError(f"{backend_method} should not be called"),
        ) as backend_call,
        pytest.raises(ValueError) as exc,
    ):
        if method_name == "predict":
            mitigator.predict(X_non_2d)
        else:
            mitigator.partial_fit(X_non_2d, Y, sensitive_features=Z)

    assert str(exc.value) == _X_NOT_2D.format(np.ndim(X_non_2d))
    backend_call.assert_not_called()


def check_2dnp(X):
    """Make sure X is a 2d float ndarray."""
    assert isinstance(X, np.ndarray)
    assert X.ndim == 2
    assert len(X.shape) == 2
    assert X.dtype == float


@pytest.mark.parametrize("fake_backend_env", ["torch"], indirect=True)
def test_validate_data(fake_backend_env):
    """Test if validate_data properly preprocesses datasets to ndarray."""
    for (X, Y, Z), _types in generate_data_combinations():
        mitigator = get_instance(fake_mixin=True)
        X, Y, Z = mitigator._validate_input(X, Y, Z)
        for x in (X, Y, Z):
            check_2dnp(x)


@pytest.mark.parametrize("fake_backend_env", ["torch"], indirect=True)
def test_validate_data_list_inputs(fake_backend_env):
    """Test if validate_data properly preprocesses list datasets to ndarray."""
    for (X, Y, Z), _types in generate_data_combinations():
        mitigator = get_instance(fake_mixin=True)
        X, Y, Z = mitigator._validate_input(X.tolist(), Y.tolist(), Z.tolist())
        for x in (X, Y, Z):
            check_2dnp(x)


@pytest.mark.parametrize("fake_backend_env", ["torch"], indirect=True)
def test_validate_data_df_inputs(fake_backend_env):
    """Test if validate_data properly preprocesses dataframes to ndarray."""
    for (X, Y, Z), _types in generate_data_combinations():
        mitigator = get_instance(fake_mixin=True)
        X, Y, Z = mitigator._validate_input(pd.DataFrame(X), pd.Series(Y), pd.DataFrame(Z))
        for x in (X, Y, Z):
            check_2dnp(x)


@pytest.mark.parametrize("fake_backend_env", ["torch", "tensorflow"], indirect=True)
def test_not_correct_backend(fake_backend_env):
    """Test if validate_data properly preprocesses dataframes to ndarray."""
    backend = "tensorflow" if fake_backend_env == "torch" else "torch"

    mitigator = get_instance(
        fake_backend=fake_backend_env,
        backend=backend,
    )
    with pytest.raises(RuntimeError):
        mitigator._validate_backend()


@pytest.mark.parametrize("fake_backend_env", [None], indirect=True)
@pytest.mark.parametrize("backend", ["torch", "tensorflow"])
def test_no_backend(backend, fake_backend_env):
    """Test if validate_data properly preprocesses dataframes to ndarray."""
    mitigator = get_instance(fake_backend=fake_backend_env, backend=backend)
    with pytest.raises(RuntimeError):
        mitigator._validate_backend()


def test_invalid_backend():
    mitigator = get_instance(fake_backend=None, backend="invalid-backend")
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Key-word argument 'backend' should be set to one of ['auto', 'torch','tensorflow']."
        ),
    ):
        mitigator._validate_backend()


@pytest.mark.parametrize("fake_backend_env", ["torch"], indirect=True)
def test_torch_backend_wrong_predictor_class(fake_backend_env):
    mitigator = get_instance(fake_backend=None, backend="torch", predictor_model="other class")
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Key-word argument 'predictor_model and adversary_model'"
            " should be set to a list or torch.nn.Module."
        ),
    ):
        mitigator._validate_backend()


@pytest.mark.parametrize("fake_backend_env", ["tensorflow"], indirect=True)
def test_tensorflow_backend_wrong_predictor_class(fake_backend_env):
    mitigator = get_instance(
        fake_backend=None, backend="tensorflow", predictor_model="other class"
    )
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Key-word argument 'predictor_model and adversary_model'"
            " should be set to a list or keras.Model."
        ),
    ):
        mitigator._validate_backend()


@pytest.mark.parametrize("fake_backend_env", ["torch"], indirect=True)
def test_validate_data_ambiguous_rows(fake_backend_env):
    """Test if an ambiguous number of rows are caught."""
    for (X, Y, Z), _types in generate_data_combinations():
        X = X[:5, :]
        mitigator = get_instance(fake_mixin=True)
        with pytest.raises(ValueError) as exc:
            mitigator._validate_input(X.tolist(), Y.tolist(), Z.tolist())
            assert (
                str(exc.value)
                == f"Input data has an ambiguous number of rows: {X.shape[0]}, {Y.shape[0]}, {Z.shape[0]}."
            )


def test_backend_engine_is_abstract():
    """BackendEngine cannot be instantiated and a subclass must implement the
    methods that have no generic implementation."""
    from fairlearn.adversarial._backend_engine import BackendEngine

    abstract = {"evaluate", "train_step", "get_optimizer", "get_model"}
    assert BackendEngine.__abstractmethods__ == abstract
    with pytest.raises(TypeError, match="abstract"):
        BackendEngine(None, None, None, None)

    class MissingModel(BackendEngine):
        def evaluate(self, X):
            pass

        def train_step(self, X, Y, A):
            pass

        def get_optimizer(self, optim_param, model):
            pass

    with pytest.raises(TypeError, match="get_model"):
        MissingModel(None, None, None, None)
