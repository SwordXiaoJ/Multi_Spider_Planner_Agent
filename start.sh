#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR/.."

# Check if already running
if [ -f "$SCRIPT_DIR/.pid" ] && kill -0 "$(cat "$SCRIPT_DIR/.pid")" 2>/dev/null; then
    echo "Central controller is already running (PID: $(cat "$SCRIPT_DIR/.pid"))"
    exit 1
fi

# Activate venv
source "$SCRIPT_DIR/venv/bin/activate"

# Start server
echo "Starting PiCrawler Central Controller..."
echo "Press Ctrl+C to stop"
echo "---"
DISCOVERY_MODE=ads ADS_SERVER_ADDRESS=localhost:8888 python -m Multi_Spider_Planner_Agent.main 2>&1
