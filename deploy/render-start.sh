#!/bin/bash
set -euo pipefail

: "${HYDRADB_TOKEN:?Set HYDRADB_TOKEN in the Render environment}"
: "${GEMINI_API_KEY:?Set GEMINI_API_KEY in the Render environment}"

export CLOUD_PROVIDER=local
export LOCAL_PATH=/tmp/hydradb-data
export GRAPH_NAMESPACE=default
export GRAPH_ID=default
export GRAPH_CELL_ID=cell-0
export GRAPH_CELLS=cell-0
export GRAPH_NODE_ID=node-0
export GRAPH_ADVERTISED_BOLT_ADDR=127.0.0.1:7687
export GRAPH_BOLT_NODE_ADDRESSES=node-0=127.0.0.1:7687
export GRAPH_AUTH_TOKEN_FILE=/tmp/hydradb-auth-token
export GRAPH_ALLOW_PLAINTEXT=true
export GRAPH_USAGE_REPORT_ENABLED=false
export RUST_MIN_STACK=33554432

mkdir -p "$LOCAL_PATH"
printf '%s' "$HYDRADB_TOKEN" > "$GRAPH_AUTH_TOKEN_FILE"
chmod 600 "$GRAPH_AUTH_TOKEN_FILE"

/usr/local/bin/graph-node &
hydradb_pid=$!
api_pid=

cleanup() {
    if [ -n "$api_pid" ]; then
        kill -TERM "$api_pid" 2>/dev/null || true
    fi
    kill -TERM "$hydradb_pid" 2>/dev/null || true
    wait "$api_pid" 2>/dev/null || true
    wait "$hydradb_pid" 2>/dev/null || true
}

trap cleanup EXIT INT TERM

ready=false
for attempt in $(seq 1 60); do
    if python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9090/readyz', timeout=2).read()" 2>/dev/null; then
        ready=true
        break
    fi
    if ! kill -0 "$hydradb_pid" 2>/dev/null; then
        wait "$hydradb_pid"
        exit 1
    fi
    sleep 2
done

if [ "$ready" != true ]; then
    echo "HydraDB did not become ready in time" >&2
    exit 1
fi

uvicorn contractgraph.server:app \
    --host 0.0.0.0 \
    --port "${PORT:-10000}" &
api_pid=$!
wait "$api_pid"
