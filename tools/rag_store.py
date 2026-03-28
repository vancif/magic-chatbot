import asyncio
from datetime import datetime
import hashlib
import logging
import os
import ssl
from dataclasses import dataclass
from typing import Any, cast

import chromadb
import certifi
import httpx
from openai import AsyncOpenAI

logger = logging.getLogger(__name__)


@dataclass
class IngestionResult:
    source: str
    chunks_ingested: int


class AzureChromaRagStore:
    """
    Minimal RAG backend:
    - embeddings via Azure OpenAI-compatible embeddings endpoint
    - local persistent vectors via ChromaDB
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        embedding_deployment_name: str,
        persist_directory: str = ".rag_chroma",
        collection_name: str = "knowledge",
        chunk_size_chars: int = 1200,
        overlap_chars: int = 200,
    ) -> None:
        self._embedding_deployment_name = embedding_deployment_name
        self._chunk_size_chars = chunk_size_chars
        self._overlap_chars = overlap_chars
        self._http_verify = self._resolve_http_verify()

        self._openai_client = AsyncOpenAI(base_url=base_url, api_key=api_key)
        self._chroma_client = chromadb.PersistentClient(path=persist_directory)
        self._collection = self._chroma_client.get_or_create_collection(name=collection_name)

    async def ingest_from_url(self, source: str) -> IngestionResult:
        text = await self._download_text(source)
        chunks = self._chunk_text(text)
        if not chunks:
            raise ValueError("Downloaded document is empty after preprocessing")

        # Replace prior chunks for this source to avoid duplicates during re-ingestion.
        await asyncio.to_thread(self._delete_source_if_exists, source)

        ids = [self._build_chunk_id(source, idx) for idx in range(len(chunks))]
        embeddings = await self._embed_texts(chunks)
        metadatas: list[dict[str, str | int]] = [
            {
                "source": source,
                "chunk_index": idx,
                "chunk_count": len(chunks),
            }
            for idx in range(len(chunks))
        ]
        collection: Any = self._collection

        await asyncio.to_thread(
            lambda: collection.upsert(
                ids=ids,
                embeddings=embeddings,
                metadatas=metadatas,
                documents=chunks,
            )
        )

        logger.debug("Ingested source=%s chunks=%s", source, len(chunks))
        return IngestionResult(source=source, chunks_ingested=len(chunks))


    async def ingest_from_text(self, text: str, source: str = "training_data") -> IngestionResult:
        now = datetime.now().isoformat()
        source = f"{source}_{now}"
        chunks = self._chunk_text(text)
        if not chunks:
            raise ValueError("Input text is empty after preprocessing")
        else:
            ids = [self._build_chunk_id(source, idx) for idx in range(len(chunks))]
            embeddings = await self._embed_texts(chunks)
            metadatas: list[dict[str, str | int]] = [
                {
                    "source": source,
                    "chunk_index": idx,
                    "chunk_count": len(chunks),
                }
                for idx in range(len(chunks))
            ]
            collection: Any = self._collection

            await asyncio.to_thread(
                lambda: collection.upsert(
                    ids=ids,
                    embeddings=embeddings,
                    metadatas=metadatas,
                    documents=chunks,
                )
            )

            logger.debug("Ingested source=%s chunks=%s", source, len(chunks))
            return IngestionResult(source=source, chunks_ingested=len(chunks))

    async def search(
        self,
        query: str,
        top_k: int = 4,
        max_distance: float | None = None,
    ) -> list[dict[str, Any]]:
        query = query.strip()
        if not query:
            return []

        query_embedding = (await self._embed_texts([query]))[0]

        collection: Any = self._collection
        result: Any = await asyncio.to_thread(
            lambda: collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )  # pyright: ignore[reportArgumentType]
        )

        result_dict = cast(dict[str, Any], result or {})
        documents_block = cast(list[list[Any]], result_dict.get("documents") or [[]])
        metadatas_block = cast(list[list[Any]], result_dict.get("metadatas") or [[]])
        distances_block = cast(list[list[Any]], result_dict.get("distances") or [[]])

        documents = documents_block[0]
        metadatas = metadatas_block[0]
        distances = distances_block[0]

        if not documents:
            logger.debug(
                "RAG search returned no candidates query=%r top_k=%s max_distance=%s",
                query,
                top_k,
                max_distance,
            )

        rows: list[dict[str, Any]] = []
        for doc, metadata, distance in zip(documents, metadatas, distances):
            # Lower distance means more similar; drop weak matches above the threshold.
            if max_distance is not None and distance is not None and distance > max_distance:
                continue
            source = (metadata or {}).get("source", "unknown")
            rows.append(
                {
                    "text": doc,
                    "source": source,
                    "chunk_index": (metadata or {}).get("chunk_index", -1),
                    "distance": distance,
                }
            )

        if not rows and documents:
            logger.debug(
                "RAG search filtered out all candidates query=%r top_k=%s max_distance=%s raw_distances=%s raw_sources=%s",
                query,
                top_k,
                max_distance,
                distances,
                [
                    (metadata or {}).get("source", "unknown")
                    for metadata in metadatas
                ],
            )
        return rows

    async def _download_text(self, source: str) -> str:
        try:
            async with httpx.AsyncClient(
                timeout=30.0,
                follow_redirects=True,
                verify=self._http_verify,
                trust_env=True,
            ) as client:
                response = await client.get(source)
                response.raise_for_status()
        except httpx.ConnectError as exc:
            if "CERTIFICATE_VERIFY_FAILED" in str(exc):
                raise RuntimeError(
                    "TLS certificate verification failed while downloading source URL. "
                    "Set RAG_HTTP_CA_BUNDLE to a valid CA bundle path (PEM), or set "
                    "SSL_CERT_FILE/REQUESTS_CA_BUNDLE if your environment uses a custom "
                    "enterprise root certificate. If your enterprise TLS chain is "
                    "non-compliant with OpenSSL strict checks, set "
                    "RAG_HTTP_RELAX_X509_STRICT=true."
                ) from exc
            raise

        content_type = response.headers.get("content-type", "")
        if "text/plain" not in content_type and "text/" not in content_type:
            logger.warning(
                "source=%s returned content-type=%s; continuing ingestion as plain text",
                source,
                content_type,
            )

        return response.text

    def _resolve_http_verify(self) -> str | ssl.SSLContext:
        # Start with certifi roots for normal public HTTPS trust.
        ssl_context = ssl.create_default_context(cafile=certifi.where())

        relax_x509_strict = (
            os.environ.get("RAG_HTTP_RELAX_X509_STRICT", "false").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        if relax_x509_strict and hasattr(ssl, "VERIFY_X509_STRICT"):
            # Keep TLS verification enabled, but relax strict extension checks for
            # enterprise TLS roots that are non-compliant with OpenSSL strict mode.
            ssl_context.verify_flags &= ~ssl.VERIFY_X509_STRICT

        # Optionally add enterprise/private root certificates on top.
        ca_bundle = os.environ.get("RAG_HTTP_CA_BUNDLE", "").strip()
        if ca_bundle:
            if not os.path.isfile(ca_bundle):
                raise ValueError(
                    f"RAG_HTTP_CA_BUNDLE does not point to a file: {ca_bundle}"
                )
            ssl_context.load_verify_locations(cafile=ca_bundle)
            return ssl_context

        return ssl_context

    def _chunk_text(self, text: str) -> list[str]:
        cleaned = text.replace("\r\n", "\n").strip()
        if not cleaned:
            return []

        chunks: list[str] = []
        start = 0
        text_len = len(cleaned)
        while start < text_len:
            end = min(start + self._chunk_size_chars, text_len)
            chunk = cleaned[start:end].strip()
            if chunk:
                chunks.append(chunk)
            if end >= text_len:
                break
            start = max(0, end - self._overlap_chars)
        return chunks

    async def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        embeddings: list[list[float]] = []
        batch_size = 32
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = await self._openai_client.embeddings.create(
                model=self._embedding_deployment_name,
                input=batch,
            )
            embeddings.extend(item.embedding for item in response.data)
        return embeddings

    def _delete_source_if_exists(self, source: str) -> None:
        existing = self._collection.get(where={"source": source}, include=[])
        existing_ids = existing.get("ids", [])
        if existing_ids:
            self._collection.delete(ids=existing_ids)

    @staticmethod
    def _build_chunk_id(source: str, chunk_index: int) -> str:
        digest = hashlib.sha1(source.encode("utf-8")).hexdigest()[:16]
        return f"{digest}-{chunk_index}"


_rag_store_singleton: AzureChromaRagStore | None = None


def get_rag_store() -> AzureChromaRagStore:
    global _rag_store_singleton
    if _rag_store_singleton is None:
        _rag_store_singleton = AzureChromaRagStore(
            base_url=os.environ["AZURE_OPENAI_BASE_URL"],
            api_key=os.environ["AZURE_AI_API_KEY"],
            embedding_deployment_name=os.environ[
                "AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT_NAME"
            ],
            persist_directory=os.environ.get("CHROMA_PERSIST_DIR", ".rag_chroma"),
        )
    return _rag_store_singleton
