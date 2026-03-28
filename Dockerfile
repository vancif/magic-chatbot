FROM python:3.13-slim

WORKDIR /app

RUN apt-get update \
	&& apt-get install -y --no-install-recommends gosu \
	&& rm -rf /var/lib/apt/lists/*

# Copy only requirements first to leverage Docker layer caching
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code (after deps are installed)
COPY . .

COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

RUN chmod +x /usr/local/bin/docker-entrypoint.sh

# Absolute path used by ChromaDB inside the container (must match the volume mount target)
ENV CHROMA_PERSIST_DIR=/app/.rag_chroma

# Drop privileges to a non-root user for security
RUN useradd --uid 1000 --create-home appuser \
	&& mkdir -p /app/.rag_chroma \
	&& chown -R appuser:appuser /app

ENTRYPOINT ["docker-entrypoint.sh"]

EXPOSE 8000

CMD ["python", "main.py"]