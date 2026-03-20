import asyncio
import logging
import uuid
from typing import Optional

import httpx

from .config import A2A_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)


class A2AClient:
    """Send A2A JSON-RPC messages to PiCrawler agents via plain HTTP POST."""

    async def send_task(
        self,
        host: str,
        port: int,
        prompt: str,
        metadata: Optional[dict] = None,
    ) -> dict:
        """Send a single A2A message/send to a Pi agent and wait for response."""
        url = f"http://{host}:{port}/"
        msg_id = str(uuid.uuid4())

        message = {
            "messageId": msg_id,
            "role": "user",
            "parts": [{"kind": "text", "text": prompt}],
        }
        if metadata:
            message["metadata"] = metadata

        payload = {
            "jsonrpc": "2.0",
            "method": "message/send",
            "id": msg_id,
            "params": {"message": message},
        }

        try:
            async with httpx.AsyncClient(timeout=A2A_TIMEOUT_SECONDS) as client:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()

            # Extract text and structured data from A2A response
            result = data.get("result", {})
            parts = result.get("parts", [])
            text_parts = [p["text"] for p in parts if p.get("kind") == "text"]
            response_text = "\n".join(text_parts) if text_parts else str(result)

            # Extract structured fields from result metadata or text
            result_meta = result.get("metadata", {})
            structured = {}

            # Try parsing structured JSON from text (Pi may embed it)
            import json as _json
            for p in parts:
                if p.get("kind") == "data":
                    structured = p.get("data", {})
                    break

            # Also check if metadata contains structured fields
            for key in ["detections", "area_covered_pct", "mission_time_ms",
                        "search_pattern", "waypoints_completed", "waypoints_total",
                        "mission_status", "spatial_memory"]:
                if key in result_meta:
                    structured[key] = result_meta[key]

            return {
                "status": "success",
                "host": host,
                "port": port,
                "message_id": msg_id,
                "response": response_text,
                "structured": structured,
                "raw": data,
            }
        except Exception as e:
            logger.error(f"A2A send failed to {host}:{port}: {e}")
            return {
                "status": "error",
                "host": host,
                "port": port,
                "message_id": msg_id,
                "error": str(e),
            }

    async def send_task_to_multiple(
        self,
        agents: list[dict],
        prompt: str,
        metadata: Optional[dict] = None,
    ) -> list[dict]:
        """Send the same task to multiple agents in parallel."""
        tasks = [
            self.send_task(agent["host"], agent["port"], prompt, metadata)
            for agent in agents
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        processed = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed.append({
                    "status": "error",
                    "host": agents[i]["host"],
                    "port": agents[i]["port"],
                    "error": str(result),
                })
            else:
                result["agent_id"] = agents[i].get("id", f"agent-{i}")
                processed.append(result)
        return processed
