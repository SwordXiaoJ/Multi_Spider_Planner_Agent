import base64
import logging
import os
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

import httpx
from fastapi import FastAPI, Query, Request as FastAPIRequest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from .a2a_client import A2AClient
from .detection_engine import SearchMission, run_search_mission, get_active_missions, has_active_mission, get_latest_annotated_frame, wait_for_new_frame, wait_for_new_detections, cancel_mission, complete_mission, cancel_all_missions
from .discovery import AgentDiscovery
from .face_registry import face_registry
from .llm_config import create_vision_llm
from .detection_memory import detection_memory
from .planner import run_planner
from .yolo_detector import detect_frame

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"

# ---------------------------------------------------------------------------
# Conversation context: remember recent tasks for "do that again" etc.
# ---------------------------------------------------------------------------
_conversation_history: list[dict] = []  # [{prompt, result, timestamp}]
MAX_HISTORY = 20

app = FastAPI(title="PiCrawler Central Controller", version="1.0.0")


@app.on_event("shutdown")
async def shutdown_event():
    """Cancel all active missions so the server can exit cleanly."""
    cancel_all_missions()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------


class SearchRequest(BaseModel):
    prompt: str
    target_type: Optional[str] = None
    strategy: Optional[str] = Field(default="parallel", description="single/parallel/sequential")
    agents: Optional[list[str]] = Field(default=None, description="Specific agent IDs to use")


class AgentResult(BaseModel):
    agent_id: str = ""
    status: str = ""
    response: Optional[str] = None
    error: Optional[str] = None
    structured: Optional[dict] = None


class SearchResponse(BaseModel):
    task_id: str
    status: str
    agents_used: list[str] = []
    results: list[AgentResult] = []
    summary: str = ""
    error: Optional[str] = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root():
    """Serve the frontend UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health():
    return {"status": "ok", "service": "central-controller"}


@app.get("/api/agents")
async def list_agents():
    """List all agents and their online status."""
    discovery = AgentDiscovery()
    online = await discovery.get_online_agents()

    all_agents = []
    for oa in online:
        all_agents.append({
            "id": oa["id"],
            "host": oa["host"],
            "port": oa["port"],
            "status": "online",
            "uptime_s": oa.get("uptime_s"),
            "mock_mode": oa.get("mock_mode"),
            "busy": oa.get("busy", False),
            "current_task": oa.get("current_task"),
        })

    return {"agents": all_agents, "online_count": len(online), "total_count": len(online)}


@app.get("/api/agents/{agent_id}/health")
async def agent_health(agent_id: str):
    """Health check a specific agent."""
    from .config import PI_AGENTS

    agent = next((a for a in PI_AGENTS if a["id"] == agent_id), None)
    if not agent:
        return {"error": f"Unknown agent: {agent_id}", "status": "not_found"}

    discovery = AgentDiscovery()
    health = await discovery.health_check(agent["host"], agent["port"])
    if health:
        return {"agent_id": agent_id, "status": "online", "health": health}
    return {"agent_id": agent_id, "status": "offline"}


@app.get("/api/agents/{agent_id}/status")
async def agent_status(agent_id: str):
    """Get real-time status (position, posture) from a Pi agent."""
    from .config import PI_AGENTS, HEALTH_CHECK_TIMEOUT

    agent = next((a for a in PI_AGENTS if a["id"] == agent_id), None)
    if not agent:
        return {"error": f"Unknown agent: {agent_id}", "status": "not_found"}

    try:
        async with httpx.AsyncClient(timeout=HEALTH_CHECK_TIMEOUT) as client:
            resp = await client.get(f"http://{agent['host']}:{agent['port']}/status")
            resp.raise_for_status()
            return resp.json()
    except Exception as e:
        return {"error": str(e), "status": "unreachable"}


@app.get("/api/agents/{agent_id}/camera")
async def agent_camera(agent_id: str):
    """Proxy camera frame from a Pi agent as JPEG."""
    from fastapi.responses import Response
    from .config import PI_AGENTS

    agent = next((a for a in PI_AGENTS if a["id"] == agent_id), None)
    if not agent:
        return {"error": f"Unknown agent: {agent_id}"}

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"http://{agent['host']}:{agent['port']}/camera/frame")
            resp.raise_for_status()
            return Response(content=resp.content, media_type="image/jpeg")
    except Exception as e:
        return {"error": str(e)}


@app.post("/api/yolo/detect")
async def yolo_detect(
    agent_id: Optional[str] = Query(default=None, description="Agent to capture from"),
    conf: float = Query(default=0.25, ge=0.05, le=0.95, description="Confidence threshold"),
):
    """Capture a frame from Pi and run YOLO object detection on Central."""
    from fastapi.responses import Response
    from .config import PI_AGENTS

    # Find agent
    if agent_id:
        agent = next((a for a in PI_AGENTS if a["id"] == agent_id), None)
        if not agent:
            return {"error": f"Unknown agent: {agent_id}"}
    else:
        discovery = AgentDiscovery()
        online = await discovery.get_online_agents()
        if not online:
            return {"error": "No agents online"}
        agent = online[0]
        agent_id = agent["id"]

    # Capture frame
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"http://{agent['host']}:{agent['port']}/camera/frame")
            resp.raise_for_status()
            image_data = resp.content
    except Exception as e:
        return {"error": f"Failed to capture frame: {e}"}

    # Run YOLO
    result = detect_frame(image_data, conf_threshold=conf)
    if "error" in result:
        return result

    # Store detections in memory
    if result["detections"]:
        detection_memory.record_detections(
            agent_id=agent_id,
            task_type="yolo",
            target_type="object",
            detections=[
                {
                    "label": d["label"],
                    "confidence": d["confidence"],
                    "x_cm": 0,
                    "y_cm": 0,
                }
                for d in result["detections"]
            ],
        )

    return {
        "agent_id": agent_id,
        "detections": result["detections"],
        "inference_ms": result["inference_ms"],
        "image_size": f"{result['image_width']}x{result['image_height']}",
        "detection_count": len(result["detections"]),
    }


@app.post("/api/yolo/detect/image")
async def yolo_detect_image(
    agent_id: Optional[str] = Query(default=None),
    conf: float = Query(default=0.25, ge=0.05, le=0.95),
):
    """Same as /api/yolo/detect but returns the annotated JPEG image."""
    from fastapi.responses import Response
    from .config import PI_AGENTS

    if agent_id:
        agent = next((a for a in PI_AGENTS if a["id"] == agent_id), None)
        if not agent:
            return {"error": f"Unknown agent: {agent_id}"}
    else:
        discovery = AgentDiscovery()
        online = await discovery.get_online_agents()
        if not online:
            return {"error": "No agents online"}
        agent = online[0]

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"http://{agent['host']}:{agent['port']}/camera/frame")
            resp.raise_for_status()
            image_data = resp.content
    except Exception as e:
        return {"error": f"Failed to capture frame: {e}"}

    result = detect_frame(image_data, conf_threshold=conf)
    if "error" in result:
        return result

    return Response(content=result["annotated_jpeg"], media_type="image/jpeg")


@app.get("/api/yolo/stream/{agent_id}")
async def yolo_stream(agent_id: str):
    """SSE stream: continuously grab frames from Pi, run YOLO, send results."""
    from fastapi.responses import StreamingResponse
    from .config import PI_AGENTS
    import asyncio
    import json as _json

    agent = next((a for a in PI_AGENTS if a["id"] == agent_id), None)
    if not agent:
        return {"error": f"Unknown agent: {agent_id}"}

    async def event_generator():
        while True:
            try:
                async with httpx.AsyncClient(timeout=5) as client:
                    resp = await client.get(f"http://{agent['host']}:{agent['port']}/camera/frame")
                    resp.raise_for_status()
                    image_data = resp.content

                result = detect_frame(image_data, conf_threshold=0.3)
                event_data = {
                    "detections": result.get("detections", []),
                    "inference_ms": result.get("inference_ms", 0),
                    "detection_count": len(result.get("detections", [])),
                }
                yield f"data: {_json.dumps(event_data)}\n\n"
            except Exception as e:
                yield f"data: {_json.dumps({'error': str(e)})}\n\n"

            await asyncio.sleep(0.5)  # ~2 FPS for YOLO analysis

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/detections/stream/{agent_id}")
async def detection_overlay_stream(agent_id: str):
    """SSE stream of detection bbox data from active missions (for canvas overlay).
    Reuses already-computed YOLO results — no extra inference or MJPEG connection."""
    from fastapi.responses import StreamingResponse
    import asyncio
    import json as _json

    async def event_generator():
        while True:
            if not has_active_mission(agent_id):
                # No mission — send empty detections so frontend clears overlay
                yield f"data: {_json.dumps({'detections': []})}\n\n"
                await asyncio.sleep(1)
                continue

            result = await wait_for_new_detections(agent_id, timeout=1.0)
            if result:
                yield f"data: {_json.dumps(result)}\n\n"
            else:
                yield f"data: {_json.dumps({'detections': []})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/stream/{agent_id}")
async def annotated_stream(agent_id: str):
    """MJPEG stream — shows YOLO-annotated frames from detection engine when a
    mission is active, otherwise proxies raw camera feed."""
    from fastapi.responses import StreamingResponse
    from .yolo_detector import grab_mjpeg_frame
    import asyncio

    discovery = AgentDiscovery()
    online = await discovery.get_online_agents()
    agent = next((a for a in online if a["id"] == agent_id), None)
    if not agent:
        return {"error": f"Agent not found: {agent_id}"}

    host = agent["host"]

    async def mjpeg_generator():
        boundary = b"--frame\r\n"
        while True:
            try:
                async with httpx.AsyncClient(timeout=5) as client:
                    async with client.stream("GET", f"http://{host}:9000/mjpg") as resp:
                        buf = b""
                        async for chunk in resp.aiter_bytes(8192):
                            buf += chunk
                            frame = grab_mjpeg_frame(buf)
                            if frame is None:
                                if len(buf) > 500_000:
                                    buf = buf[-100_000:]
                                continue
                            buf = buf[buf.find(b'\xff\xd9') + 2:]

                            yield (
                                boundary
                                + b"Content-Type: image/jpeg\r\n"
                                + f"Content-Length: {len(frame)}\r\n\r\n".encode()
                                + frame
                                + b"\r\n"
                            )
            except Exception:
                await asyncio.sleep(1)

    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/api/vision/analyze")
async def vision_analyze(
    agent_id: Optional[str] = Query(default=None, description="Agent to capture from"),
    question: str = Query(default="What do you see in this image? Describe everything.", description="Question about the image"),
):
    """Capture a frame from Pi's camera and analyze it with GPT-4o vision."""
    from .config import PI_AGENTS, HEALTH_CHECK_TIMEOUT

    # Find agent to capture from
    if agent_id:
        agent = next((a for a in PI_AGENTS if a["id"] == agent_id), None)
        if not agent:
            return {"error": f"Unknown agent: {agent_id}"}
    else:
        discovery = AgentDiscovery()
        online = await discovery.get_online_agents()
        if not online:
            return {"error": "No agents online"}
        agent = online[0]
        agent_id = agent["id"]

    # Capture frame from Pi
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"http://{agent['host']}:{agent['port']}/camera/frame")
            resp.raise_for_status()
            image_data = resp.content
            content_type = resp.headers.get("content-type", "image/jpeg")
    except Exception as e:
        logger.error(f"Vision: failed to capture frame from {agent_id}: {e}")
        return {"error": f"Failed to capture frame: {e}"}

    # Encode image as base64 for GPT-4o
    b64_image = base64.b64encode(image_data).decode("utf-8")
    logger.info(f"Vision: captured {len(image_data)} bytes from {agent_id}, analyzing...")

    # Send to GPT-4o vision
    try:
        from langchain_core.messages import HumanMessage

        vision_llm = create_vision_llm()
        message = HumanMessage(content=[
            {"type": "text", "text": f"You are analyzing a camera feed from a PiCrawler robot. {question}"},
            {"type": "image_url", "image_url": {"url": f"data:{content_type};base64,{b64_image}"}},
        ])
        response = await vision_llm.ainvoke([message])
        analysis = response.content

        logger.info(f"Vision: analysis complete for {agent_id}")
        return {
            "agent_id": agent_id,
            "question": question,
            "analysis": analysis,
            "image_size_bytes": len(image_data),
        }
    except Exception as e:
        logger.error(f"Vision: GPT-4o analysis failed: {e}")
        return {"error": f"Vision analysis failed: {e}"}


@app.post("/api/voice")
async def voice_command(
    duration: int = Query(default=5, ge=1, le=30, description="Recording duration in seconds"),
    strategy: Optional[str] = Query(default=None),
):
    """Record voice from the first online Pi, transcribe with Whisper, then execute."""
    task_id = f"task-{uuid.uuid4().hex[:8]}"

    # Step 1: Find an online Pi to record from
    discovery = AgentDiscovery()
    online = await discovery.get_online_agents()
    if not online:
        return SearchResponse(task_id=task_id, status="failed", error="No agents online for voice recording")

    pi = online[0]
    record_url = f"http://{pi['host']}:{pi['port']}/voice/record?duration={duration}"
    logger.info(f"[{task_id}] Voice: recording {duration}s from {pi['id']} ({pi['host']})")

    # Step 2: Record audio from Pi
    try:
        async with httpx.AsyncClient(timeout=duration + 30) as client:
            resp = await client.post(record_url)
            resp.raise_for_status()
            wav_data = resp.content
        logger.info(f"[{task_id}] Voice: received {len(wav_data)} bytes WAV")
    except Exception as e:
        logger.error(f"[{task_id}] Voice: recording failed: {e}")
        return SearchResponse(task_id=task_id, status="failed", error=f"Recording failed: {e}")

    # Step 3: Transcribe with Whisper
    try:
        openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(wav_data)
            tmp_path = f.name

        with open(tmp_path, "rb") as audio_file:
            transcript = await openai_client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language="en",
            )
        os.unlink(tmp_path)
        prompt = transcript.text.strip()
        logger.info(f"[{task_id}] Voice: transcribed -> '{prompt}'")

        if not prompt:
            return SearchResponse(task_id=task_id, status="failed", error="No speech detected")

    except Exception as e:
        logger.error(f"[{task_id}] Voice: transcription failed: {e}")
        return SearchResponse(task_id=task_id, status="failed", error=f"Transcription failed: {e}")

    # Step 4: Run planner with transcribed text
    try:
        result = await run_planner(prompt=prompt, strategy=strategy or "")
        agent_results = result.get("agent_results", [])
        agents_used = [r.get("agent_id", "") for r in agent_results]

        return {
            "task_id": task_id,
            "status": "completed" if not result.get("error") else "partial",
            "transcript": prompt,
            "agents_used": agents_used,
            "results": [
                {
                    "agent_id": r.get("agent_id", ""),
                    "status": r.get("status", "unknown"),
                    "response": r.get("response"),
                    "error": r.get("error"),
                }
                for r in agent_results
            ],
            "summary": result.get("summary", ""),
            "error": result.get("error"),
        }
    except Exception as e:
        logger.exception(f"[{task_id}] Voice: planner failed")
        return {"task_id": task_id, "status": "failed", "transcript": prompt, "error": str(e)}


# ---------------------------------------------------------------------------
# Memory / History endpoints
# ---------------------------------------------------------------------------


@app.get("/api/memory/detections")
async def memory_detections(
    limit: int = Query(default=50, ge=1, le=500),
    target_type: Optional[str] = Query(default=None),
):
    """Get recent detection history."""
    return {"detections": detection_memory.get_recent_detections(limit, target_type)}


@app.get("/api/memory/missions")
async def memory_missions(limit: int = Query(default=20, ge=1, le=100)):
    """Get recent mission history."""
    return {"missions": detection_memory.get_recent_missions(limit)}


@app.get("/api/memory/summary")
async def memory_summary():
    """Get detection statistics summary."""
    return detection_memory.get_detection_summary()


@app.delete("/api/memory")
async def memory_clear():
    """Clear all detection history."""
    detection_memory.clear()
    return {"status": "cleared"}


@app.get("/api/context/history")
async def context_history(limit: int = Query(default=10, ge=1, le=50)):
    """Get recent conversation history (prompts only)."""
    recent = _conversation_history[-limit:]
    return {
        "history": [
            {"prompt": h["prompt"], "timestamp": h["timestamp"]}
            for h in reversed(recent)
        ]
    }


# ---------------------------------------------------------------------------
# Fast Path: keyword-based matching, skip LLM entirely
# ---------------------------------------------------------------------------

# Maps keyword phrases to steps metadata
_FAST_PATH_ACTIONS = {
    "forward": {"task_type": "direct_control", "action": "forward"},
    "go ahead": {"task_type": "direct_control", "action": "forward"},
    "move forward": {"task_type": "direct_control", "action": "forward"},
    "backward": {"task_type": "direct_control", "action": "backward"},
    "go back": {"task_type": "direct_control", "action": "backward"},
    "move back": {"task_type": "direct_control", "action": "backward"},
    "reverse": {"task_type": "direct_control", "action": "backward"},
    "turn left": {"task_type": "direct_control", "action": "turn_left"},
    "turn right": {"task_type": "direct_control", "action": "turn_right"},
    "stand up": {"task_type": "direct_control", "action": "stand_up"},
    "get up": {"task_type": "direct_control", "action": "stand_up"},
    "sit down": {"task_type": "direct_control", "action": "sit_down"},
    "crouch": {"task_type": "direct_control", "action": "sit_down"},
    "stop": {"task_type": "direct_control", "action": "stop"},
    "halt": {"task_type": "direct_control", "action": "stop"},
    "push up": {"task_type": "direct_control", "action": "push_up"},
    "pushup": {"task_type": "direct_control", "action": "push_up"},
    "do push ups": {"task_type": "direct_control", "action": "push_up"},
    "wave": {"task_type": "direct_control", "action": "wave"},
    "say hi": {"task_type": "direct_control", "action": "wave"},
    "look left": {"task_type": "direct_control", "action": "look_left"},
    "look right": {"task_type": "direct_control", "action": "look_right"},
    "look up": {"task_type": "direct_control", "action": "look_up"},
    "look down": {"task_type": "direct_control", "action": "look_down"},
    "dance": {"task_type": "direct_control", "action": "dance"},
    "detect faces": {"task_type": "agent", "target_type": "face", "search_pattern": "stationary"},
    "detect colors": {"task_type": "agent", "target_type": "color", "search_pattern": "stationary"},
    "scan for qr codes": {"task_type": "agent", "target_type": "qr_code", "search_pattern": "stationary"},
    "detect any objects": {"task_type": "agent", "target_type": "any", "search_pattern": "stationary"},
    "patrol": {"task_type": "agent", "target_type": "any", "search_pattern": "patrol"},
    # Note: conditional prompts (e.g. "detect faces, if found wave") go through the full
    # LLM pipeline, not fast path. Pi's LLM handles the conditional logic.
}

# Context-aware phrases that reference previous tasks
_CONTEXT_PHRASES = {
    "do that again": "repeat",
    "do it again": "repeat",
    "again": "repeat",
    "repeat": "repeat",
    "再来一次": "repeat",
    "one more time": "repeat",
    "what happened": "last_result",
    "what was the result": "last_result",
    "结果怎么样": "last_result",
    "last result": "last_result",
}


def _resolve_context_prompt(prompt: str) -> tuple[Optional[str], Optional[dict]]:
    """Resolve context-aware prompts. Returns (resolved_prompt, cached_result) or (None, None)."""
    p = prompt.strip().lower().rstrip(".!?")

    for phrase, action in _CONTEXT_PHRASES.items():
        if p == phrase or p.startswith(phrase):
            if action == "repeat" and _conversation_history:
                last = _conversation_history[-1]
                logger.info(f"Context: repeating last prompt: {last['prompt']}")
                return last["prompt"], None
            elif action == "last_result" and _conversation_history:
                last = _conversation_history[-1]
                return None, last  # Return cached result directly
    return None, None


def _try_fast_path(prompt: str) -> Optional[dict]:
    """Try to match prompt to a known simple command. Returns metadata or None."""
    p = prompt.strip().lower().rstrip(".")
    match = _FAST_PATH_ACTIONS.get(p)
    if not match:
        return None

    step = {
        "task_type": match["task_type"],
        "target_type": match.get("target_type", "none"),
        "search_pattern": match.get("search_pattern", "none"),
        "action": match.get("action", "none"),
        "description": prompt,
    }
    return {"steps": [step], "total_steps": 1}


async def _execute_fast_path(task_id: str, prompt: str, metadata: dict) -> SearchResponse:
    """Execute a fast-path command: discover first online agent, send directly, no LLM."""
    start_time = datetime.utcnow().timestamp()

    discovery = AgentDiscovery()
    online = await discovery.get_online_agents()
    if not online:
        return SearchResponse(task_id=task_id, status="failed", error="No agents online")

    agent = online[0]
    client = A2AClient()
    result = await client.send_task(agent["host"], agent["port"], prompt, metadata)
    result["agent_id"] = agent["id"]

    latency = int((datetime.utcnow().timestamp() - start_time) * 1000)
    step = metadata["steps"][0]
    action_desc = step.get("action") or step.get("target_type") or step.get("task_type")

    logger.info(f"[{task_id}] Fast path: {action_desc} -> {agent['id']} ({latency}ms)")

    return SearchResponse(
        task_id=task_id,
        status="completed" if result.get("status") == "success" else "failed",
        agents_used=[agent["id"]],
        results=[AgentResult(
            agent_id=agent["id"],
            status=result.get("status", "unknown"),
            response=result.get("response"),
            error=result.get("error"),
            structured=result.get("structured"),
        )],
        summary=f"Fast path: {action_desc} executed on {agent['id']} [{latency}ms]",
        error=result.get("error"),
    )


@app.post("/api/search", response_model=SearchResponse)
async def search(request: SearchRequest):
    """Submit a search/patrol task to the PiCrawler agents."""
    task_id = f"task-{uuid.uuid4().hex[:8]}"
    logger.info(f"[{task_id}] Search request: {request.prompt}")

    # --- Conversation context: resolve "do that again", "last result" etc. ---
    resolved_prompt, cached = _resolve_context_prompt(request.prompt)
    if cached is not None:
        # Return last result directly
        logger.info(f"[{task_id}] Context: returning cached last result")
        last_resp = cached.get("response", {})
        return SearchResponse(
            task_id=task_id,
            status=last_resp.get("status", "completed"),
            agents_used=last_resp.get("agents_used", []),
            results=[AgentResult(**r) for r in last_resp.get("results", [])],
            summary=f"[Previous result for: {cached['prompt']}]\n{last_resp.get('summary', '')}",
        )
    if resolved_prompt:
        request.prompt = resolved_prompt
        logger.info(f"[{task_id}] Context resolved to: {request.prompt}")

    # --- Fast path: exact keyword match, skip all LLM calls ---
    fast_meta = _try_fast_path(request.prompt)
    if fast_meta:
        logger.info(f"[{task_id}] Fast path matched: {fast_meta['steps'][0]}")
        resp = await _execute_fast_path(task_id, request.prompt, fast_meta)
        _save_to_history(request.prompt, resp)
        return resp

    # --- Full LangGraph pipeline for complex/ambiguous prompts ---
    try:
        result = await run_planner(
            prompt=request.prompt,
            strategy=request.strategy or "parallel",
            agents=request.agents,
        )

        agent_results = result.get("agent_results", [])
        agents_used = [r.get("agent_id", "") for r in agent_results]

        resp = SearchResponse(
            task_id=task_id,
            status="completed" if not result.get("error") else "partial",
            agents_used=agents_used,
            results=[
                AgentResult(
                    agent_id=r.get("agent_id", ""),
                    status=r.get("status", "unknown"),
                    response=r.get("response"),
                    error=r.get("error"),
                    structured=r.get("structured"),
                )
                for r in agent_results
            ],
            summary=result.get("summary", ""),
            error=result.get("error"),
        )
        _save_to_history(request.prompt, resp)
        return resp
    except Exception as e:
        logger.exception(f"[{task_id}] Search failed")
        return SearchResponse(
            task_id=task_id,
            status="failed",
            error=str(e),
        )


# ---------------------------------------------------------------------------
# Face Registry endpoints
# ---------------------------------------------------------------------------


@app.post("/api/faces/register")
async def register_face(
    name: str = Query(description="Name of the person"),
    agent_id: Optional[str] = Query(default=None, description="Agent to capture photo from (or upload)"),
):
    """Register a face by capturing from Pi camera. Send image as POST body,
    or omit body to auto-capture from the specified agent."""
    from fastapi import Request
    from .config import PI_AGENTS

    # Try to read uploaded image from request body
    from starlette.requests import Request as StarletteRequest
    import starlette

    # We'll handle this via a separate upload endpoint
    # This endpoint captures from Pi camera
    if agent_id:
        agent = next((a for a in PI_AGENTS if a["id"] == agent_id), None)
        if not agent:
            return {"error": f"Unknown agent: {agent_id}"}
    else:
        discovery = AgentDiscovery()
        online = await discovery.get_online_agents()
        if not online:
            return {"error": "No agents online"}
        agent = online[0]
        agent_id = agent["id"]

    # Capture frame from Pi
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"http://{agent['host']}:{agent['port']}/camera/frame")
            resp.raise_for_status()
            image_data = resp.content
    except Exception as e:
        return {"error": f"Failed to capture frame: {e}"}

    result = face_registry.register(name, image_data)
    return result


@app.post("/api/faces/register/upload")
async def register_face_upload(
    request: FastAPIRequest,
    name: str = Query(description="Name of the person"),
):
    """Register a face by uploading raw JPEG in request body.
    Can be used by Pi agents or frontend to register a face directly."""
    image_data = await request.body()
    if not image_data or len(image_data) < 100:
        return {"error": "No valid image data in request body"}

    result = face_registry.register(name, image_data)
    return result


@app.delete("/api/faces/{name}")
async def unregister_face(name: str):
    """Remove a registered face."""
    return face_registry.unregister(name)


@app.get("/api/faces")
async def list_faces():
    """List all registered faces."""
    return {"faces": face_registry.list_faces()}


@app.post("/api/faces/identify")
async def identify_face(
    request: FastAPIRequest,
    threshold: float = Query(default=0.7, ge=0.3, le=0.99),
    agent_id: Optional[str] = Query(default=None, description="Which agent is sending this frame"),
):
    """Identify faces in a JPEG image sent by Pi agent.

    Pi detects a face locally (Vilib), then sends the full frame here.
    Central runs MTCNN + InceptionResnetV1 against the face registry.

    Request: raw JPEG body (Content-Type: image/jpeg)
    Response: {"matches": [...], "faces_detected": N, "faces_matched": N}
    """
    image_data = await request.body()
    if not image_data:
        return {"error": "No image data in request body"}

    if len(image_data) < 100:
        return {"error": f"Image data too small ({len(image_data)} bytes), expected JPEG"}

    # Run face detection + recognition against registry
    from .face_registry import detect_and_embed_all
    all_faces = detect_and_embed_all(image_data)
    faces_detected = len(all_faces)

    matches = face_registry.match(image_data, threshold=threshold)

    # Log for debugging
    src = agent_id or "unknown"
    logger.info(f"Face identify from {src}: {faces_detected} faces detected, {len(matches)} matched, frame={len(image_data)} bytes")

    # Record to detection memory if matches found
    if matches and agent_id:
        detection_memory.record_detections(
            agent_id=agent_id,
            task_type="face_identify",
            target_type="face",
            detections=[
                {
                    "label": m["name"],
                    "confidence": m["similarity"],
                    "x_cm": 0,
                    "y_cm": 0,
                }
                for m in matches
            ],
        )

    return {
        "matches": matches,
        "faces_detected": faces_detected,
        "faces_matched": len(matches),
        "registered_count": len(face_registry.list_faces()),
    }


@app.post("/api/faces/match")
async def match_faces(
    agent_id: Optional[str] = Query(default=None),
    threshold: float = Query(default=0.7, ge=0.3, le=0.99),
):
    """Capture a frame and match faces against the registry."""
    from .config import PI_AGENTS

    if agent_id:
        agent = next((a for a in PI_AGENTS if a["id"] == agent_id), None)
        if not agent:
            return {"error": f"Unknown agent: {agent_id}"}
    else:
        discovery = AgentDiscovery()
        online = await discovery.get_online_agents()
        if not online:
            return {"error": "No agents online"}
        agent = online[0]
        agent_id = agent["id"]

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(f"http://{agent['host']}:{agent['port']}/camera/frame")
            resp.raise_for_status()
            image_data = resp.content
    except Exception as e:
        return {"error": f"Failed to capture frame: {e}"}

    matches = face_registry.match(image_data, threshold=threshold)
    return {
        "agent_id": agent_id,
        "matches": matches,
        "registered_count": len(face_registry.list_faces()),
    }


# ---------------------------------------------------------------------------
# Search Mission endpoints (Central does all detection)
# ---------------------------------------------------------------------------


@app.post("/api/mission/start")
async def start_mission(
    target_type: str = Query(default="face", description="What to detect: face, object, color, qr_code, any"),
    target_name: str = Query(default="", description="For face: specific person name (optional)"),
    task_goal: str = Query(default="", description="Full task goal for Pi's LLM (e.g. 'find John and wave')"),
    search_pattern: str = Query(default="patrol", description="'stationary' or 'patrol'"),
    agent_id: Optional[str] = Query(default=None),
):
    """Start a search mission: Pi patrols, Central watches stream and pushes observations."""
    from .config import PI_AGENTS

    # If searching for a specific person, check they're registered
    if target_type == "face" and target_name:
        registered = face_registry.list_faces()
        if not any(f["name"].lower() == target_name.lower() for f in registered):
            return {"error": f"'{target_name}' is not registered. Register their face first via /api/faces/register"}

    # Find agent
    if agent_id:
        agent = next((a for a in PI_AGENTS if a["id"] == agent_id), None)
        if not agent:
            return {"error": f"Unknown agent: {agent_id}"}
    else:
        discovery = AgentDiscovery()
        online = await discovery.get_online_agents()
        if not online:
            return {"error": "No agents online"}
        agent = online[0]
        agent_id = agent["id"]

    mission = SearchMission(
        mission_id=str(uuid.uuid4())[:8],
        agent_id=agent_id,
        host=agent["host"],
        port=agent["port"],
        target_type=target_type,
        target_name=target_name,
        task_goal=task_goal or f"Search for {target_type}" + (f" ({target_name})" if target_name else ""),
        search_pattern=search_pattern,
    )

    # Run mission in background
    import asyncio
    asyncio.create_task(run_search_mission(mission))

    return {
        "status": "started",
        "mission_id": mission.mission_id,
        "target_type": target_type,
        "target_name": target_name,
        "task_goal": mission.task_goal,
        "agent_id": agent_id,
    }


@app.get("/api/mission/active")
async def active_missions():
    """Get all active search missions."""
    return {"missions": get_active_missions()}


@app.post("/api/mission/{mission_id}/cancel")
async def cancel_active_mission(mission_id: str):
    """Cancel an active search mission."""
    if cancel_mission(mission_id):
        return {"status": "cancelled", "mission_id": mission_id}
    return {"error": f"Mission {mission_id} not found or already completed"}


@app.post("/api/mission/{mission_id}/complete")
async def complete_active_mission(mission_id: str):
    """Pi calls this to signal that it has completed its task.
    Central stops watching the stream and ends the mission."""
    if complete_mission(mission_id):
        return {"status": "completed", "mission_id": mission_id}
    return {"error": f"Mission {mission_id} not found or already completed"}


def _save_to_history(prompt: str, response: SearchResponse):
    """Save task to conversation history."""
    _conversation_history.append({
        "prompt": prompt,
        "response": response.model_dump(),
        "timestamp": datetime.utcnow().isoformat(),
    })
    # Keep only recent history
    while len(_conversation_history) > MAX_HISTORY:
        _conversation_history.pop(0)
