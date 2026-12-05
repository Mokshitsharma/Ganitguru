"""GanitGuru API.

    python -m ganitguru.server.app          # this PC only (127.0.0.1:8000)
    python -m ganitguru.server.app --lan    # also reachable from other devices on the same Wi-Fi

POST /evaluate   form fields or JSON:
                   question (alias: text), student_steps (one step per line, or a JSON list, optional),
                   student_answer (optional), engine=scratch|api|both, lang=en|hi
                 image (file) only when ENABLE_VISION=true; otherwise 400.
                 Saved to the logged-in student's history; anonymous checks are saved without a student.
POST /auth/register  student_id + pin (4-6 digits, set by a parent) -> logs in (HttpOnly cookie)
POST /auth/login     student_id + pin -> logs in. 5 wrong PINs lock the account for 15 minutes.
POST /auth/logout    GET /auth/me
GET  /health     engine/model status
GET  /syllabus   chapters and topic tags
GET  /students/{student_id}/history     past evaluations (only for the logged-in student)
GET  /students/{student_id}/handwriting handwriting score over time (only for the logged-in student)
GET  /           upload page (server/static/index.html)
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from ..config import vision_enabled
from ..curriculum.syllabus import as_dict
from ..verifier import compare
from .db import DB, AuthError

log = logging.getLogger("ganitguru.server")
STATIC = Path(__file__).parent / "static"
MAX_UPLOAD = 15 * 1024 * 1024

app = FastAPI(title="GanitGuru", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")

_state: dict = {}


def db() -> DB:
    if "db" not in _state:
        _state["db"] = DB(os.environ.get("GANITGURU_DB") or Path(__file__).resolve().parents[2] / "data" / "ganitguru.db")
    return _state["db"]


def scratch_engine():
    if "scratch" not in _state:
        from ..engine1.teacher import ScratchTeacher
        _state["scratch"] = ScratchTeacher()
    return _state["scratch"]


def api_engine():
    if "api" not in _state:
        from ..engine2.teacher import APITeacher
        _state["api"] = APITeacher()
    return _state["api"]


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    out: dict = {"status": "ok", "vision_enabled": vision_enabled()}
    try:
        out["scratch"] = scratch_engine().status()
    except Exception as e:  # noqa: BLE001
        out["scratch"] = {"error": str(e)}
    try:
        out["api"] = api_engine().pool.status()
    except Exception as e:  # noqa: BLE001
        out["api"] = {"error": str(e)}
    return out


@app.get("/syllabus")
def syllabus():
    return as_dict()


SESSION_COOKIE = "gg_session"


def current_student(request: Request) -> Optional[str]:
    return db().session_student(request.cookies.get(SESSION_COOKIE))


def _require_self(request: Request, student_id: str) -> None:
    who = current_student(request)
    if who is None:
        raise HTTPException(401, "Log in to see this history.")
    if who != student_id:
        raise HTTPException(403, "You can only see your own history.")


async def _credentials(request: Request) -> tuple[str, str]:
    f, _ = await _read_request(request)
    return str(f.get("student_id") or "").strip(), str(f.get("pin") or "").strip()


def _logged_in(student_id: str) -> JSONResponse:
    resp = JSONResponse({"student_id": student_id})
    resp.set_cookie(SESSION_COOKIE, db().new_session(student_id), max_age=30 * 24 * 3600, httponly=True,
                    samesite="strict")
    return resp


_AUTH_STATUS = {"bad_input": 400, "exists": 409, "wrong": 401, "locked": 429}


@app.post("/auth/register")
async def register(request: Request):
    sid, pin = await _credentials(request)
    try:
        db().create_account(sid, pin)
    except AuthError as e:
        raise HTTPException(_AUTH_STATUS[e.code], str(e))
    return _logged_in(sid)


@app.post("/auth/login")
async def login(request: Request):
    sid, pin = await _credentials(request)
    try:
        db().check_pin(sid, pin)
    except AuthError as e:
        raise HTTPException(_AUTH_STATUS[e.code], str(e))
    return _logged_in(sid)


@app.post("/auth/logout")
def logout(request: Request):
    db().end_session(request.cookies.get(SESSION_COOKIE))
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(SESSION_COOKIE)
    return resp


@app.get("/auth/me")
def me(request: Request):
    return {"student_id": current_student(request)}


@app.get("/students/{student_id}/history")
def history(request: Request, student_id: str, limit: int = 50):
    _require_self(request, student_id)
    return db().history(student_id, limit)


@app.get("/students/{student_id}/handwriting")
def handwriting_trend(request: Request, student_id: str):
    _require_self(request, student_id)
    return db().handwriting_trend(student_id)


IMAGE_DISABLED = ("Image input is disabled: GanitGuru is in text-only mode (ENABLE_VISION=false). "
                  "Type the question, and optionally the student's working and answer, instead.")


def _run(engine_name: str, image: Optional[bytes], question: Optional[str], lang: str,
         steps: Optional[list[str]], answer: Optional[str]) -> dict:
    eng = scratch_engine() if engine_name == "scratch" else api_engine()
    return eng.evaluate(image=image, text=question, lang=lang, student_steps=steps, student_answer=answer).to_json()


def _agreement(a: dict, b: dict) -> dict:
    fa, fb = a["solution"]["final_answer"], b["solution"]["final_answer"]
    same_answer = bool(fa and fb and compare(fa, fb, "auto").equal)
    sa, sb = a["evaluation"]["student_correct"], b["evaluation"]["student_correct"]
    same_verdict = sa == sb
    return {"agree": same_answer and same_verdict, "same_final_answer": same_answer, "same_verdict": same_verdict}


def _steps(v) -> Optional[list[str]]:
    if v is None:
        return None
    if isinstance(v, list):
        items = [str(x) for x in v]
    else:
        items = str(v).splitlines()
    items = [x.strip() for x in items if x.strip()]
    return items[:40] or None


async def _read_request(request: Request) -> tuple[dict, Optional[bytes]]:
    """Accept multipart/urlencoded forms (the web page) and JSON bodies (API clients)."""
    ctype = request.headers.get("content-type", "")
    image = None
    if ctype.startswith("application/json"):
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400, "invalid JSON body")
        if not isinstance(body, dict):
            raise HTTPException(400, "JSON body must be an object")
        return body, None
    form = await request.form()
    fields = {k: v for k, v in form.items() if isinstance(v, str)}
    up = form.get("image")
    if up is not None and not isinstance(up, str) and getattr(up, "filename", ""):
        image = await up.read()
        if len(image) > MAX_UPLOAD:
            raise HTTPException(413, "image too large (max 15 MB)")
        image = image or None
        if image is not None and vision_enabled() and not _decodes(image):
            raise HTTPException(400, BAD_IMAGE)
    return fields, image


BAD_IMAGE = "Could not open this file as a photo. Please send a JPG or PNG picture of the notebook page."


def _decodes(data: bytes) -> bool:
    """True if the upload is an image OpenCV or Pillow can open (phones may send HEIC, which neither reads)."""
    import cv2
    import numpy as np
    if cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is not None:
        return True
    try:
        from io import BytesIO

        from PIL import Image
        Image.open(BytesIO(data)).verify()
        return True
    except Exception:  # noqa: BLE001 - any decode failure means "not a usable photo"
        return False


@app.post("/evaluate")
async def evaluate(request: Request):
    f, image = await _read_request(request)
    if image is not None and not vision_enabled():
        raise HTTPException(400, IMAGE_DISABLED)
    engine = str(f.get("engine") or "scratch")
    lang = str(f.get("lang") or "en")
    if engine not in ("scratch", "api", "both"):
        raise HTTPException(400, "engine must be scratch, api or both")
    if lang not in ("en", "hi"):
        raise HTTPException(400, "lang must be en or hi")
    question = str(f.get("question") or f.get("text") or "").strip()[:2000] or None
    steps = _steps(f.get("student_steps"))
    answer = str(f.get("student_answer") or "").strip()[:200] or None
    if question is None and image is None:
        raise HTTPException(400, "send a question" + (" or an image" if vision_enabled() else ""))
    sid = current_student(request)  # never trust a student_id field: only the logged-in student's history is written

    from starlette.concurrency import run_in_threadpool
    names = ["scratch", "api"] if engine == "both" else [engine]
    results: dict = {}
    for n in names:
        try:
            results[n] = await run_in_threadpool(_run, n, image, question, lang, steps, answer)
            db().save(results[n], sid)
        except ValueError as e:  # bad input caught by an engine
            if engine != "both":
                raise HTTPException(400, str(e))
            results[n] = {"error": str(e)}
        except Exception as e:  # noqa: BLE001 - report engine failure, keep the other engine's result
            log.exception("engine %s failed", n)
            results[n] = {"error": f"{type(e).__name__}: {e}"}
    if engine != "both":
        r = results[engine]
        if "error" in r:
            return JSONResponse(status_code=503, content=r)
        return r
    ok = [n for n in names if "error" not in results[n]]
    out = {"scratch": results["scratch"], "api": results["api"]}
    out["agreement"] = _agreement(results["scratch"], results["api"]) if len(ok) == 2 else None
    return out


def main(argv: Optional[list[str]] = None):
    import argparse

    import uvicorn
    ap = argparse.ArgumentParser(description="GanitGuru server")
    ap.add_argument("--lan", action="store_true",
                    help="listen on all network interfaces so phones on the same Wi-Fi can connect (default: this PC only)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    a = ap.parse_args(argv)
    host = "0.0.0.0" if a.lan else "127.0.0.1"
    if a.lan:
        log.warning("LAN mode: anyone on this network can reach the server at port %d", a.port)
    uvicorn.run("ganitguru.server.app:app", host=host, port=a.port)


if __name__ == "__main__":
    main()
