# Copyright (c) Microsoft Corporation and Fairlearn contributors.
# Licensed under the MIT License.

"""Utility methods to print system info for debugging.

Adapted from :py:func:`pandas.show_versions` and :py:func:`sklearn.show_versions`.
"""

import platform
import sys


def _get_sys_info():
    """System information.

    Returns
    -------
    sys_info : dict
        system and Python version information
    """
    python = sys.version.replace("\n", " ")

    blob = [
        ("python", python),
        ("executable", sys.executable),
        ("machine", platform.platform()),
    ]

    return dict(blob)


def _get_deps_info():
    """Overview of the installed version of main dependencies.

    This function does not import the modules to collect the version numbers
    but instead relies on standard Python package metadata.

    Returns
    -------
    deps_info: dict
        version information on relevant Python libraries
    """
    # Maps the printed name to the distribution name that importlib.metadata
    # looks up, which can differ from the import name (e.g. sklearn).
    deps = {
        "pip": "pip",
        "setuptools": "setuptools",
        "numpy": "numpy",
        "scipy": "scipy",
        "Cython": "Cython",
        "pandas": "pandas",
        "matplotlib": "matplotlib",
        "sklearn": "scikit-learn",
        "lightgbm": "lightgbm",
        "pytorch": "torch",
        "tensorflow": "tensorflow",
    }

    from fairlearn import __version__

    deps_info = {"fairlearn": __version__}

    from importlib.metadata import PackageNotFoundError, version

    for name, distribution in sorted(deps.items()):
        try:
            deps_info[name] = version(distribution)
        except PackageNotFoundError:
            deps_info[name] = None
    return deps_info


def show_versions():
    """Print useful debugging information."""
    sys_info = _get_sys_info()
    deps_info = _get_deps_info()

    print("\nSystem:")
    for k, stat in sys_info.items():
        print(f"{k:>10}: {stat}")

    print("\nPython dependencies:")
    for k, stat in deps_info.items():
        print(f"{k:>13}: {stat}")
