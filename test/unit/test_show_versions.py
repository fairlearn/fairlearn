# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

from importlib.metadata import version

import pytest

import fairlearn


def test_smoke(capsys):
    fairlearn.show_versions()
    captured = capsys.readouterr()
    # The following are not comprehensive
    assert "System:" in captured.out
    assert "    python:" in captured.out
    assert "executable:" in captured.out
    assert "   machine:" in captured.out
    assert "Python dependencies:" in captured.out
    assert "   sklearn:" in captured.out
    assert "     scipy:" in captured.out
    assert "    pandas:" in captured.out


def test_sklearn_version_is_reported(capsys):
    fairlearn.show_versions()
    captured = capsys.readouterr()
    assert f"sklearn: {version('scikit-learn')}" in captured.out


def test_pytorch_version_is_reported(capsys):
    pytest.importorskip("torch")
    fairlearn.show_versions()
    captured = capsys.readouterr()
    assert f"pytorch: {version('torch')}" in captured.out
