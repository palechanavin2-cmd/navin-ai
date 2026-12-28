#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
echo "Starting Navin AI Server on http://0.0.0.0:8000 (Zero External APIs, Unlimited Tokens)..."
exec uvicorn server.app:app --host 0.0.0.0 --port 8000
