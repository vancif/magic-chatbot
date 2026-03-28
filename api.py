import asyncio
import logging
import os
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from typing import Any, cast
from uuid import uuid4

from agent_framework.azure import AzureOpenAIResponsesClient
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Depends, Security
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel, Field, HttpUrl

from workflows.magic_chatbot_workflow import MagicChatbotWorkflow
from helpers.custom_logger import initialize_custom_log_file
from tools.rag_store import get_rag_store


load_dotenv()

# Read API key from environment
API_KEY = os.environ.get("MAGIC_CHATBOT_API_KEY")
if not API_KEY:
    raise RuntimeError("MAGIC_CHATBOT_API_KEY must be set in .env for API security.")

# Define API key header dependency (shows as Authorize in Swagger UI)
api_key_header = APIKeyHeader(
    name="x-api-key",
    auto_error=False,
    scheme_name="ApiKeyAuth",
    description="Paste your API key in the x-api-key header.",
)

async def verify_api_key(api_key: str | None = Security(api_key_header)):
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")

logger = logging.getLogger(__name__)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="User message to send to the chatbot.")


class ChatResponse(BaseModel):
    session_id: str
    reply: str


class SessionResponse(BaseModel):
    session_id: str
    message: str


class HealthResponse(BaseModel):
    status: str
    session_id: str


class IngestUrlRequest(BaseModel):
    target: HttpUrl = Field(..., description="Public URL of a txt document to ingest.")

class IngestTextRequest(BaseModel):
    target: str = Field(..., description="Raw text content to ingest.")


class IngestionAcceptedResponse(BaseModel):
    job_id: str
    status: str
    target: str


class IngestionStatusResponse(BaseModel):
    job_id: str
    status: str
    target: str
    chunks_ingested: int | None = None
    error: str | None = None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None


class RagSearchRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Semantic query for local RAG store.")
    top_k: int = Field(4, ge=1, le=10)
    max_distance: float | None = Field(None, description="Optional max distance threshold for filtering results.")


class RagSearchResponse(BaseModel):
    results: list[dict[str, Any]]


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class RagIngestionService:
    def __init__(self) -> None:
        self._rag_store = get_rag_store()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._jobs_lock = asyncio.Lock()

    async def submit(self, target: str, *, type: str) -> IngestionAcceptedResponse:
        job_id = str(uuid4())
        async with self._jobs_lock:
            self._jobs[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "target": target,
                "type": type,
                "chunks_ingested": None,
                "error": None,
                "created_at": _utcnow_iso(),
                "started_at": None,
                "finished_at": None,
            }

        asyncio.create_task(self._run(job_id, target, type))
        return IngestionAcceptedResponse(job_id=job_id, status="queued", target=target)

    async def get_status(self, job_id: str) -> IngestionStatusResponse:
        async with self._jobs_lock:
            payload = self._jobs.get(job_id)
            if payload is None:
                raise KeyError(job_id)
            return IngestionStatusResponse(**payload)
        
    async def get_jobs(self) -> list[IngestionStatusResponse]:
        async with self._jobs_lock:
            return [IngestionStatusResponse(**job) for job in self._jobs.values()]

    async def _run(self, job_id: str, target: str, type: str) -> None:
        async with self._jobs_lock:
            self._jobs[job_id]["status"] = "running"
            self._jobs[job_id]["started_at"] = _utcnow_iso()

        try:
            if type == "url":
                result = await self._rag_store.ingest_from_url(target)
            elif type == "text":
                result = await self._rag_store.ingest_from_text(target)
            else:
                raise ValueError(f"Unsupported ingestion type: {type}")

            async with self._jobs_lock:
                self._jobs[job_id]["status"] = "completed"
                self._jobs[job_id]["chunks_ingested"] = result.chunks_ingested
                self._jobs[job_id]["finished_at"] = _utcnow_iso()
        except Exception as exc:
            logger.exception("RAG ingestion failed job_id=%s target=%s", job_id, target)
            async with self._jobs_lock:
                self._jobs[job_id]["status"] = "failed"
                self._jobs[job_id]["error"] = str(exc)
                self._jobs[job_id]["finished_at"] = _utcnow_iso()


class ChatbotApiService:
    def __init__(self) -> None:
        self._client = AzureOpenAIResponsesClient(
            base_url=os.environ["AZURE_OPENAI_BASE_URL"],
            deployment_name=os.environ["AZURE_OPENAI_RESPONSES_DEPLOYMENT_NAME"],
            api_key=os.environ["AZURE_AI_API_KEY"],
        )
        self._workflow = MagicChatbotWorkflow(self._client)
        self._session_lock = asyncio.Lock()
        self._session_id = ""
        self._reset_session()

    def _reset_session(self) -> str:
        self._session = cast(Any, self._workflow).create_session()
        self._session_id = str(uuid4())
        logger.debug("Started new shared session: %s", self._session_id)
        return self._session_id

    async def chat(self, message: str) -> ChatResponse:
        cleaned_message = message.strip()
        if not cleaned_message:
            raise ValueError("message must not be empty")

        async with self._session_lock:
            result = await cast(Any, self._workflow).run(cleaned_message, session=self._session)
            return ChatResponse(session_id=self._session_id, reply=result.text)
        
    async def explain(self) -> ChatResponse:
        async with self._session_lock:
            if not self._session.writer_thinking:
                return ChatResponse(session_id=self._session_id, reply="Nothing to explain yet.")
            result = await cast(Any, self._workflow).run_explain(session=self._session)
            return ChatResponse(session_id=self._session_id, reply=result.text)

    async def start_new_session(self) -> SessionResponse:
        async with self._session_lock:
            session_id = self._reset_session()
            return SessionResponse(
                session_id=session_id,
                message="A new shared chatbot session is now active.",
            )

    async def health(self) -> HealthResponse:
        async with self._session_lock:
            return HealthResponse(status="ok", session_id=self._session_id)


def _get_chatbot_service(app: FastAPI) -> ChatbotApiService:
    service = getattr(app.state, "chatbot_service", None)
    if service is None:
        service = ChatbotApiService()
        app.state.chatbot_service = service
    return service


def _get_rag_ingestion_service(app: FastAPI) -> RagIngestionService:
    service = getattr(app.state, "rag_ingestion_service", None)
    if service is None:
        service = RagIngestionService()
        app.state.rag_ingestion_service = service
    return service


@asynccontextmanager
async def lifespan(app: FastAPI):
    initialize_custom_log_file(clear=True)
    app.state.chatbot_service = ChatbotApiService()
    app.state.rag_ingestion_service = RagIngestionService()
    yield


app = FastAPI(
    title="Magic Chatbot API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, dependencies=[Depends(verify_api_key)])
async def health(request: Request) -> HealthResponse:
    return await _get_chatbot_service(request.app).health()


@app.post("/chat", response_model=ChatResponse, dependencies=[Depends(verify_api_key)])
async def chat(request: Request, payload: ChatRequest) -> ChatResponse:
    try:
        return await _get_chatbot_service(request.app).chat(payload.message)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/session/new", response_model=SessionResponse, dependencies=[Depends(verify_api_key)])
async def start_new_session(request: Request) -> SessionResponse:
    return await _get_chatbot_service(request.app).start_new_session()


@app.post(
    "/rag/ingest/url",
    response_model=IngestionAcceptedResponse,
    dependencies=[Depends(verify_api_key)],
)
async def rag_ingest_url(request: Request, payload: IngestUrlRequest) -> IngestionAcceptedResponse:
    service = _get_rag_ingestion_service(request.app)
    return await service.submit(str(payload.target), type="url")

@app.post(
    "/rag/ingest/text",
    response_model=IngestionAcceptedResponse,
    dependencies=[Depends(verify_api_key)],
)
async def rag_ingest_text(request: Request, payload: IngestTextRequest) -> IngestionAcceptedResponse:
    service = _get_rag_ingestion_service(request.app)
    return await service.submit(str(payload.target), type="text")


@app.get(
    "/rag/jobs/{job_id}",
    response_model=IngestionStatusResponse,
    dependencies=[Depends(verify_api_key)],
)
async def rag_ingestion_status(request: Request, job_id: str) -> IngestionStatusResponse:
    service = _get_rag_ingestion_service(request.app)
    try:
        return await service.get_status(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Ingestion job not found") from exc
    

@app.get(
        "/rag/jobs",
        response_model=list[IngestionStatusResponse],
        dependencies=[Depends(verify_api_key)],
)
async def rag_ingestion_jobs(request: Request) -> list[IngestionStatusResponse]:
    service = _get_rag_ingestion_service(request.app)
    try:
        return await service.get_jobs()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Ingestion jobs not found") from exc


@app.post(
    "/rag/search",
    response_model=RagSearchResponse,
    dependencies=[Depends(verify_api_key)],
)
async def rag_search(payload: RagSearchRequest) -> RagSearchResponse:
    results = await get_rag_store().search(payload.query, top_k=payload.top_k, max_distance=payload.max_distance)
    return RagSearchResponse(results=results)

@app.get("/writer/debug", dependencies=[Depends(verify_api_key)])
async def writer_debug(request: Request) -> list[str]:
    session = request.app.state.chatbot_service._session
    return session.writer_thinking

@app.get("/explain", dependencies=[Depends(verify_api_key)])
async def explain(request: Request) -> ChatResponse:
    try:
        return await _get_chatbot_service(request.app).explain()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc