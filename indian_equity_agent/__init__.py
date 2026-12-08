"""ApexQuant / Indian Equities package root.

Adds repository `src/` directory to `sys.path` cleanly when imported from
source checkouts (including PaaS deployments such as Render) before loading subpackages.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

__version__ = "2.0.0"
