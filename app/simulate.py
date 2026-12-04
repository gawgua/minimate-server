from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse

from .dashboard import NO_CACHE, require_local

HERE = Path(__file__).parent
# Browsers only grant microphone access on localhost or HTTPS, so the simulator is local too.
router = APIRouter(prefix="/simulate", dependencies=[Depends(require_local)])


@router.get("", include_in_schema=False)
async def simulator():
    return FileResponse(HERE / "simulate.html", media_type="text/html", headers=NO_CACHE)


@router.get("/faces.json", include_in_schema=False)
async def faces():
    return FileResponse(HERE / "oled_faces.json", media_type="application/json")
