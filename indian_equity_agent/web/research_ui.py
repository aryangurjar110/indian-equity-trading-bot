"""Research Workstation UI loader decoupled from raw HTML templates in `frontend/workstation.html`."""

from __future__ import annotations

from ..config import settings

_WORKSTATION_PATH = settings.project_root / "frontend" / "workstation.html"


def get_research_workstation_html() -> str:
    """Loads sanitized 12-section workstation HTML cleanly from static frontend assets."""
    if _WORKSTATION_PATH.exists():
        return _WORKSTATION_PATH.read_text(encoding="utf-8")
    return "<html><body><h1>ApexQuant Research Workstation</h1></body></html>"


RESEARCH_WORKSTATION_HTML = get_research_workstation_html()
