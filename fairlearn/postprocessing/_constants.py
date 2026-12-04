# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

SCORE_KEY = "score"
LABEL_KEY = "label"
SENSITIVE_FEATURE_KEY = "sensitive_feature"

OUTPUT_SEPARATOR = "-" * 65

_MATPLOTLIB_IMPORT_ERROR_MESSAGE = (
    "Please make sure to install fairlearn[customplots] to use the postprocessing plots."
)
BASE_ESTIMATOR_NONE_ERROR_MESSAGE = "The base estimator cannot be `None`."
UNSEEN_SENSITIVE_FEATURES_ERROR_MESSAGE = (
    "No threshold is available for the sensitive feature values {}. Predictions can only"
    " be made for the groups seen during fit."
)
BASE_ESTIMATOR_NOT_FITTED_WARNING = (
    "`prefit=True` tells {0} that the base estimator has already been trained, so it is"
    " used as is instead of being fitted again. (The default, `prefit=False`, fits a"
    " clone of the base estimator.) However, scikit-learn's `check_is_fitted` could"
    " not confirm that the base estimator has been fitted: it raised"
    " `NotFittedError`.\n\n"
    "If you fitted the base estimator before passing it in, you can ignore this"
    " warning and continue. This typically happens when the base estimator does not"
    " set fitted attributes (ending in an underscore) the way scikit-learn estimators"
    " do, so `check_is_fitted` cannot recognize that it is fitted. In that case,"
    " please consider asking the base estimator developers to follow the scikit-learn"
    " convention.\n\n"
    "Otherwise, one of the following applies:\n"
    "(1) The base estimator has not been fitted. Fit it before passing it to {0},"
    " or use `prefit=False` so that {0} fits it.\n"
    "(2) The enclosing {0} has been cloned, which discards the fitted state of the"
    " base estimator (for instance by `sklearn.model_selection.cross_validate` or"
    " `sklearn.model_selection.GridSearchCV`). Please use `prefit=False`."
)
