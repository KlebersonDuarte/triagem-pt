"""Local complaint classification API."""

import logging
from contextlib import asynccontextmanager
from hashlib import sha256
from hmac import compare_digest
from pathlib import Path
from time import perf_counter
from typing import Literal
from uuid import UUID, uuid4

import skops.io
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException

from triage.labels import ComplaintLabel
from triage.monitoring import Monitor

logger = logging.getLogger(__name__)


class Complaint(BaseModel):
    model_config = ConfigDict(
        str_strip_whitespace=True,
        extra="forbid",
        json_schema_extra={"examples": [{"text": "O pedido ainda não chegou"}]},
    )
    text: str = Field(strict=True, min_length=3, max_length=5000)


class ModelInfo(BaseModel):
    name: Literal["character", "word"]
    version: str = Field(pattern=r"^m-[0-9a-f]{32}$")
    domain: Literal["complaints-pt-br"]
    macro_f1: float = Field(ge=0, le=1)


class Metadata(ModelInfo):
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class Prediction(BaseModel):
    label: ComplaintLabel
    confidence: float = Field(ge=0, le=1)
    model_version: str
    request_id: UUID


class Error(BaseModel):
    code: str
    message: str
    request_id: UUID


def error(status: int, code: str, message: str) -> JSONResponse:
    body = Error(code=code, message=message, request_id=uuid4())
    if status == 500:
        logger.error("Prediction failed. Request ID %s", body.request_id)
    return JSONResponse(status_code=status, content=body.model_dump(mode="json"))


def load_model(folder: Path, *, pointer: str = "metadata.json"):
    metadata = Metadata.model_validate_json((folder / pointer).read_bytes())
    payload = (folder / f"{metadata.version}.skops").read_bytes()
    if not compare_digest(sha256(payload).hexdigest(), metadata.sha256):
        raise ValueError("Invalid model checksum.")
    model = skops.io.loads(payload, trusted=[])
    if set(model.classes_) != set(ComplaintLabel):
        raise ValueError("Unexpected model classes.")
    model.predict_proba(["startup check"])
    return model, metadata


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.monitor = Monitor()
    try:
        app.state.model, app.state.info = load_model(Path("model"))
    except Exception:
        app.state.model = None
        logger.error("Model unavailable. Check the export and restart the API.")
    yield


app = FastAPI(title="TriagemPT", lifespan=lifespan)


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    message = {404: "Route not found.", 405: "Method not allowed."}
    response = error(
        exc.status_code, "http_error", message.get(exc.status_code, "Invalid request.")
    )
    if exc.headers:
        response.headers.update(exc.headers)
    return response


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    return error(
        422, "invalid_input", "Send only the text field with 3 to 5000 characters."
    )


@app.middleware("http")
async def handle_failures(request: Request, call_next):
    start = perf_counter()
    response = await checked_request(request, call_next)
    if request.method == "POST" and request.url.path == "/predict":
        request.app.state.monitor.record(
            response.status_code,
            (perf_counter() - start) * 1000,
            getattr(request.state, "observation", None),
        )
    return response


async def checked_request(request: Request, call_next):
    try:
        if request.method == "POST":
            # This local API accepts bounded JSON bodies, not streaming uploads.
            length = request.headers.get("content-length", "")
            if (
                "transfer-encoding" in request.headers
                or not length.isascii()
                or not length.isdecimal()
            ):
                return error(411, "length_required", "Content-Length is required.")
            length = length.lstrip("0") or "0"
            if len(length) > 5 or int(length) > 65536:
                return error(413, "payload_too_large", "Request exceeds 64 KiB.")
        return await call_next(request)
    except Exception:
        return error(500, "internal_error", "Unable to process the request.")


def unavailable():
    return error(503, "model_unavailable", "Model unavailable.")


@app.get("/metrics", summary="Inspect aggregate prediction traffic and drift")
def metrics(request: Request):
    state = request.app.state
    version = state.info.version if state.model is not None else None
    return {"model_version": version, **state.monitor.snapshot()}


@app.get("/health", summary="Check readiness")
def health(request: Request):
    if request.app.state.model is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "unavailable",
                "model_ready": False,
                **Error(
                    code="model_unavailable",
                    message="Model unavailable.",
                    request_id=uuid4(),
                ).model_dump(mode="json"),
            },
        )
    return {"status": "ok", "model_ready": True}


@app.get(
    "/model/info",
    response_model=ModelInfo,
    responses={503: {"model": Error}},
    summary="Inspect the loaded model",
)
def model_info(request: Request):
    return (
        request.app.state.info if request.app.state.model is not None else unavailable()
    )


@app.post(
    "/predict",
    response_model=Prediction,
    responses={status: {"model": Error} for status in (411, 413, 422, 500, 503)},
    summary="Classify a Brazilian Portuguese complaint",
)
def predict(body: Complaint, request: Request):
    model = request.app.state.model
    if model is None:
        return unavailable()
    probabilities = model.predict_proba([body.text])[0]
    index = probabilities.argmax()
    result = Prediction(
        label=model.classes_[index],
        confidence=float(probabilities[index]),
        model_version=request.app.state.info.version,
        request_id=uuid4(),
    )
    request.state.observation = result.label, len(body.text)
    return result
