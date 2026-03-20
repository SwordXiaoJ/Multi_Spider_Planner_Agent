import os

# Pi agent addresses - add/change IPs as needed
PI_AGENTS = [
    {"id": "crawler-alpha", "host": os.getenv("PI_ALPHA_HOST", "192.168.1.101"), "port": 9004},
    {"id": "crawler-beta",  "host": os.getenv("PI_BETA_HOST",  "192.168.1.102"), "port": 9004},
    {"id": "crawler-gamma", "host": os.getenv("PI_GAMMA_HOST", "192.168.1.103"), "port": 9004},
    {"id": "crawler-delta", "host": os.getenv("PI_DELTA_HOST", "192.168.1.104"), "port": 9004},
]

GATEWAY_PORT = int(os.getenv("GATEWAY_PORT", "8080"))
PLANNER_PORT = int(os.getenv("PLANNER_PORT", "8083"))

# Discovery mode: "static" (hardcoded PI_AGENTS) or "ads" (Agent Directory Service)
DISCOVERY_MODE = os.getenv("DISCOVERY_MODE", "static").lower()
ADS_SERVER_ADDRESS = os.getenv("ADS_SERVER_ADDRESS", "localhost:8888")

# Timeouts
A2A_TIMEOUT_SECONDS = int(os.getenv("A2A_TIMEOUT", "120"))
HEALTH_CHECK_TIMEOUT = int(os.getenv("HEALTH_CHECK_TIMEOUT", "10"))
