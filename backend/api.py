import logging

from ipaddress import ip_address
from pathlib import Path
from threading import RLock

from fastapi import (
    FastAPI,
    HTTPException,
    Request,
    Response
)

from fastapi.staticfiles import StaticFiles

from pydantic import BaseModel, Field

from backend.data_loader import (
    list_wildfires,
    get_wildfire_info
)

from backend.agent import (
    run_agent,
    MAX_QUESTION_LENGTH
)

from backend.memory import conversation_memory

from backend.tools import normalize_wildfire_id

from backend.visualization import (
    LAYER_CATALOG,
    list_layers,
    get_layer_png,
    get_layer_metadata
)

from backend.rate_limiter import (
    RateLimiter,
    RateLimitExceeded
)


logger = logging.getLogger(__name__)


app = FastAPI(
    title="Wildfire AI Agent API",
    description=(
        "Geospatial Foundation Model & "
        "Agentic AI for Wildfire Assessment"
    ),
    version="1.0.0"
)


active_sessions = set()

session_lock = RLock()

rate_limiter = RateLimiter()


NO_WILDFIRE_SELECTED_RESPONSE = (
    "Please select a wildfire region "
    "from the left panel first."
)


class ChatRequest(BaseModel):

    session_id: str = Field(
        min_length=36,
        max_length=36
    )

    question: str = Field(
        min_length=1,
        max_length=MAX_QUESTION_LENGTH
    )

    selected_wildfire_id: str | None = Field(
        default=None,
        max_length=32
    )

    active_layer_id: str | None = Field(
        default=None,
        max_length=32
    )


class SessionRequest(BaseModel):

    session_id: str = Field(
        min_length=36,
        max_length=36
    )


def get_client_ip(request: Request):

    forwarded_for = request.headers.get(
        "x-forwarded-for",
        ""
    )

    if forwarded_for:

        candidate = forwarded_for.split(",")[0].strip()

        try:

            return str(ip_address(candidate))

        except ValueError:

            pass

    if request.client is None:

        raise HTTPException(
            status_code=400,
            detail="Client address is unavailable."
        )

    return request.client.host


def validate_session(session_id):

    try:

        conversation_memory.get_turn_count(
            session_id
        )

    except ValueError:

        raise HTTPException(
            status_code=404,
            detail="Session not found."
        )


def acquire_session(session_id):

    with session_lock:

        validate_session(session_id)

        if session_id in active_sessions:

            raise HTTPException(
                status_code=409,
                detail=(
                    "Another request is already being "
                    "processed for this session."
                )
            )

        active_sessions.add(session_id)


def release_session(session_id):

    with session_lock:

        active_sessions.discard(session_id)


def validate_wildfire(wildfire_id):

    try:

        return normalize_wildfire_id(
            wildfire_id
        )

    except ValueError:

        raise HTTPException(
            status_code=404,
            detail=(
                "Wildfire region not found. "
                "Available regions are Wildfire 1-5."
            )
        )


def validate_selected_wildfire(wildfire_id):

    if wildfire_id is None or not wildfire_id.strip():

        raise HTTPException(
            status_code=400,
            detail={
                "message": (
                    NO_WILDFIRE_SELECTED_RESPONSE
                ),
                "reason": "wildfire_not_selected"
            }
        )

    return validate_wildfire(
        wildfire_id
    )


def validate_layer(layer_id):

    if layer_id not in LAYER_CATALOG:

        raise HTTPException(
            status_code=404,
            detail="Map layer not found."
        )

    return layer_id


def validate_active_layer(active_layer_id):

    if active_layer_id is None:

        return None

    active_layer_id = active_layer_id.strip()

    if active_layer_id not in LAYER_CATALOG:

        raise HTTPException(
            status_code=400,
            detail={
                "message": (
                    "The selected visualization layer "
                    "is not supported."
                ),
                "reason": "invalid_active_layer"
            }
        )

    return active_layer_id


@app.get("/api")
def root():

    return {
        "application": "Wildfire AI Agent",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/api/health")
def health_check():

    return {
        "status": "healthy"
    }


@app.get("/api/usage")
def get_usage(request: Request):

    client_ip = get_client_ip(request)

    try:

        return rate_limiter.get_usage(
            client_ip
        )

    except Exception as error:

        logger.error(
            "Usage retrieval failed: %s",
            type(error).__name__
        )

        raise HTTPException(
            status_code=503,
            detail="Usage information is unavailable."
        ) from error


@app.get("/api/wildfires")
def get_wildfires():

    wildfires = list_wildfires()

    return {
        "count": len(wildfires),
        "wildfires": wildfires
    }


@app.get("/api/wildfires/{wildfire_id}")
def get_wildfire(wildfire_id: str):

    wildfire_id = validate_wildfire(
        wildfire_id
    )

    return get_wildfire_info(
        wildfire_id
    )


@app.get("/api/layers")
def get_layers():

    layers = list_layers()

    return {
        "count": len(layers),
        "layers": layers
    }


@app.get(
    "/api/wildfires/{wildfire_id}/layers/"
    "{layer_id}/metadata"
)
def layer_metadata(
    wildfire_id: str,
    layer_id: str
):

    wildfire_id = validate_wildfire(
        wildfire_id
    )

    layer_id = validate_layer(
        layer_id
    )

    try:

        metadata = get_layer_metadata(
            wildfire_id,
            layer_id
        )

        metadata["image_url"] = (
            f"/api/wildfires/{wildfire_id}"
            f"/layers/{layer_id}/image"
        )

        return metadata

    except Exception as error:

        logger.error(
            "Layer metadata generation failed: %s",
            type(error).__name__
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Map layer metadata could not be generated."
            )
        ) from error


@app.get(
    "/api/wildfires/{wildfire_id}/layers/"
    "{layer_id}/image",
    response_class=Response,
    responses={
        200: {
            "content": {
                "image/png": {}
            },
            "description": "Generated map layer PNG"
        }
    }
)
def layer_image(
    wildfire_id: str,
    layer_id: str
):

    wildfire_id = validate_wildfire(
        wildfire_id
    )

    layer_id = validate_layer(
        layer_id
    )

    try:

        png = get_layer_png(
            wildfire_id,
            layer_id
        )

        return Response(
            content=png,
            media_type="image/png",
            headers={
                "Cache-Control": "no-store",
                "Content-Disposition": (
                    f'inline; filename="'
                    f'{wildfire_id}_{layer_id}.png"'
                )
            }
        )

    except Exception as error:

        logger.error(
            "Layer image generation failed: %s",
            type(error).__name__
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Map layer image could not be generated."
            )
        ) from error


@app.post("/api/session", status_code=201)
def create_session():

    with session_lock:

        session_id = (
            conversation_memory.create_session()
        )

    return {
        "session_id": session_id,
        "status": "created",
        "history_turns": 0
    }


@app.post("/api/chat")
def chat(
    request: ChatRequest,
    http_request: Request
):

    question = request.question.strip()

    if not question:

        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty."
        )

    selected_wildfire_id = (
        validate_selected_wildfire(
            request.selected_wildfire_id
        )
    )

    active_layer_id = validate_active_layer(
        request.active_layer_id
    )

    client_ip = get_client_ip(
        http_request
    )

    acquire_session(
        request.session_id
    )

    rate_slot_acquired = False

    try:

        rate_limiter.acquire(
            client_ip
        )

        rate_slot_acquired = True

        result = run_agent(
            question=question,
            session_id=request.session_id,
            selected_wildfire_id=selected_wildfire_id,
            active_layer_id=active_layer_id
        )

    except RateLimitExceeded as error:

        logger.info(
            "Chat request rejected by rate limiter: %s",
            error.reason
        )

        raise HTTPException(
            status_code=429,
            detail={
                "message": str(error),
                "reason": error.reason,
                "retry_after": error.retry_after
            },
            headers={
                "Retry-After": str(
                    error.retry_after
                )
            }
        ) from error

    except Exception as error:

        logger.error(
            "Chat request failed: %s",
            type(error).__name__
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "The analysis service is temporarily "
                "unavailable. Please try again later."
            )
        ) from error

    finally:

        if rate_slot_acquired:

            rate_limiter.release()

        release_session(
            request.session_id
        )

    try:

        result["usage"] = (
            rate_limiter.get_usage(
                client_ip
            )
        )

    except Exception as error:

        logger.warning(
            "Usage retrieval failed: %s",
            type(error).__name__
        )

        result["usage"] = None

    return result


@app.post("/api/session/reset")
def reset_session(request: SessionRequest):

    acquire_session(
        request.session_id
    )

    try:

        conversation_memory.clear_session(
            request.session_id
        )

        return {
            "session_id": request.session_id,
            "status": "reset",
            "history_turns": 0
        }

    except ValueError:

        raise HTTPException(
            status_code=404,
            detail="Session not found."
        )

    finally:

        release_session(
            request.session_id
        )


@app.delete("/api/session/{session_id}")
def delete_session(session_id: str):

    acquire_session(session_id)

    try:

        deleted = (
            conversation_memory.delete_session(
                session_id
            )
        )

        if not deleted:

            raise HTTPException(
                status_code=404,
                detail="Session not found."
            )

        return {
            "session_id": session_id,
            "status": "deleted"
        }

    finally:

        release_session(session_id)


# Serve the production React frontend.

ROOT_DIR = Path(__file__).resolve().parents[1]

FRONTEND_DIST_DIR = (
    ROOT_DIR / "frontend" / "dist"
)

if FRONTEND_DIST_DIR.is_dir():

    app.mount(
        "/",
        StaticFiles(
            directory=str(FRONTEND_DIST_DIR),
            html=True
        ),
        name="frontend"
    )