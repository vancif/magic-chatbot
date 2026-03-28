#!/bin/sh
set -eu

mkdir -p "${CHROMA_PERSIST_DIR}"
chown -R appuser:appuser "${CHROMA_PERSIST_DIR}"

exec gosu appuser "$@"
