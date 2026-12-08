"""NiceGUI's test entry point: the real workbench app over a throwaway workspace.

``runpy`` executes this file for every test that uses the ``user`` fixture, so
each test gets a fresh context. The test reads it back through
``aiagents.workbench.pages.current()``.
"""

import tempfile
from pathlib import Path

from aiagents.config import load_settings
import aiagents.workbench as workbench

workspace = Path(tempfile.mkdtemp(prefix="aiagents-workbench-ui-"))
settings = load_settings({"AIAGENTS_WORKSPACE_ROOT": str(workspace)})
options = workbench.WorkbenchOptions(root=workspace / "data")
app, context = workbench.create_app(settings, options)
