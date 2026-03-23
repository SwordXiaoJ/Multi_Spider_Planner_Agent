#!/bin/bash
# Stop PiCrawler Central Controller

PID=$(pgrep -f "python -m Multi_Spider_Planner_Agent.main")

if [ -z "$PID" ]; then
    echo "Central controller is not running."
    exit 0
fi

echo "Stopping Central controller (PID: $PID)..."
kill "$PID" 2>/dev/null
sleep 2

# Force kill if still running
if kill -0 "$PID" 2>/dev/null; then
    echo "Force killing..."
    kill -9 "$PID" 2>/dev/null
fi

echo "Stopped."
