"""Shared pytest setup.

The page tests need NiceGUI's user-simulation plugin. It is loaded only when
NiceGUI is installed, so the rest of the suite still runs without the
``workbench`` dependency group.
"""

import importlib.util

import pytest

HAS_NICEGUI = importlib.util.find_spec("nicegui") is not None

if HAS_NICEGUI:
    pytest_plugins = ["nicegui.testing.user_plugin"]


def pytest_collection_modifyitems(config, items):
    if HAS_NICEGUI:
        return
    skip = pytest.mark.skip(reason="需要 NiceGUI：uv sync --group workbench")
    for item in items:
        if item.path.name == "test_workbench_ui.py":
            item.add_marker(skip)
