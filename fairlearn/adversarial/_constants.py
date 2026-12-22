# Copyright (c) Fairlearn contributors.
# Licensed under the MIT License.

_IMPORT_ERROR_MESSAGE = "Please make sure to install {} in order to use this module."
_ARG_ERROR_MESSAGE = "Argument '{}' should be set to {}."
_KWARG_ERROR_MESSAGE = "Key-word argument '{}' should be set to {}."
_TYPE_CHECK_ERROR = "Data does not follow distribution assumption '{}'."
_TYPE_COMPLIANCE_ERROR = _TYPE_CHECK_ERROR + " The data looks '{}'."
_INVALID_DATA = (
    "Data of '{}' can not be interpreted. Only continuous data or array " + "with only 0s and 1s."
)
_INVALID_OHE = "One-hot-encoded matrix does not contain precisely 0 and 1"
_PREDICTION_FUNCTION_AMBIGUOUS = "Unknown label type"
_DIST_TYPE_NOT_IMPLEMENTED = (
    "BackendEngine {} has no loss function defined for the given " + "distribution type {}."
)
_PROGRESS_UPDATE = (
    "|%s>%s| Epoch: %s/%s, Batch: %s%s/%s, ETA: %.2f sec. Loss (pred/adv): %.2f/%.2f"
)
_NOT_IMPLEMENTED = "Interface-class method has not been implemented"
_NO_DATA = "Haven't seen data yet. Call fit or partial_fit first to set up."
_NO_LOSS = (
    "Can not interpret {}. Please provide a callable as key-word argument. "
    + "Or, pass 'binary', 'category', or 'continuous'. "
)
_TYPE_UNKNOWN_ERROR = "Unknown label type."
_CALLBACK_RETURNS_ERROR = "Callback function returned a non-boolean value"
_X_NOT_2D = "Expected 'X' to be a two-dimensional array, but got an array with {} dimension(s)."
