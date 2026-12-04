from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

UI_STATIC_DIR = Path(__file__).resolve().parents[2] / "ui" / "static"

router = APIRouter(tags=["Web Console"])


@router.get("/ui", include_in_schema=False)
@router.get("/ui/", include_in_schema=False)
def web_console() -> FileResponse:
    """Serve the built-in Enterprise Knowledge Intelligence Web Console."""
    return FileResponse(
        UI_STATIC_DIR / "index.html",
        media_type="text/html",
        headers={"Cache-Control": "no-store"},
    )
