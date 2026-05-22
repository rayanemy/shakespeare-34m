"""Pytest bootstrap for local package imports.

The repo is not installed as a package during grading, so we add the
project root to ``sys.path`` to make ``data`` and ``model`` importable.
"""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
