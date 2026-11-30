#!/usr/bin/env bash
set -euo pipefail

# Start FastMCP server (HTTP :8080, slow-loop metrics :8001)
python -u -m src.mcp.server &
MCP_PID=$!

# Start telemetry, drift, and retraining daemon (fast-loop metrics :8000)
python -u scripts/telemetry_daemon.py --port 8000 &
DAEMON_PID=$!

cleanup() {
  kill -TERM "$MCP_PID" "$DAEMON_PID" 2>/dev/null || true
  wait "$MCP_PID" "$DAEMON_PID" 2>/dev/null || true
}
trap cleanup SIGTERM SIGINT

# Exit if either loop exits so the container supervisor detects failure
wait -n "$MCP_PID" "$DAEMON_PID"
EXIT_CODE=$?
cleanup
exit "$EXIT_CODE"