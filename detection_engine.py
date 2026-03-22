"""
Central Detection Engine — Central is the "eyes", Pi is the "brain".

Central watches Pi's MJPEG stream and pushes detection results (observations)
to Pi. Pi's local LLM decides what to do based on observations + its task goal.

For search tasks:
1. Central sends patrol command to Pi (with task_goal so Pi knows the mission)
2. Central continuously pulls frames from Pi's MJPEG stream
3. Central runs detection (YOLO / face recognition) on each frame
4. When detections found → Central pushes observations to Pi
5. Pi's LLM decides next action autonomously
6. Mission ends when Pi signals completion or timeout

For detect tasks (stationary):
1. Central continuously pulls frames from Pi's MJPEG stream
2. Central runs detection and pushes observations to Pi
3. Pi decides what to do
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

import httpx

from .a2a_client import A2AClient
from .config import GATEWAY_PORT
from .yolo_detector import grab_mjpeg_frame, detect_frame

logger = logging.getLogger(__name__)


def _get_central_ip() -> str:
    """Get Central's IP address reachable by Pi."""
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


# How often to grab and analyze a frame (seconds)
FRAME_INTERVAL = 0.5
# Max time for a search mission before timeout (seconds)
MISSION_TIMEOUT_STATIONARY = 20
MISSION_TIMEOUT_PATROL = 180
# MJPEG stream read timeout
STREAM_READ_TIMEOUT = 5
# Pi camera stream port (remote_stream.py runs on this port)
CAMERA_PORT = 9000
# Min interval between observation pushes to Pi (seconds)
OBSERVATION_PUSH_INTERVAL = 2.0


@dataclass
class SearchMission:
    """Represents a running Central-detection search mission."""
    mission_id: str
    agent_id: str
    host: str
    port: int
    target_type: str = "any"           # face, object, color, qr_code, any
    target_name: str = ""              # for face: specific person name
    task_goal: str = ""                # full user intent — Pi uses this for LLM decisions
    search_pattern: str = "patrol"
    report_all: bool = False            # True = observe/report task, push all detections
    threshold: float = 0.7             # face similarity threshold / YOLO confidence
    status: str = "pending"            # pending, searching, completed, failed, cancelled
    start_time: float = 0.0
    frames_analyzed: int = 0
    observations_pushed: int = 0       # how many observation pushes to Pi
    detections: list = field(default_factory=list)   # all detections accumulated
    match_result: Optional[dict] = None              # first target match (for reporting)
    error: Optional[str] = None
    _cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    _complete_event: asyncio.Event = field(default_factory=asyncio.Event)
    _last_push_time: float = 0.0

    def cancel(self):
        self._cancel_event.set()

    def complete(self):
        """Mark mission as completed (called when Pi signals done)."""
        self._complete_event.set()

    @property
    def is_cancelled(self):
        return self._cancel_event.is_set()

    @property
    def is_completed_by_pi(self):
        return self._complete_event.is_set()

    @property
    def elapsed_s(self):
        return round(time.time() - self.start_time, 1) if self.start_time else 0

    def to_dict(self) -> dict:
        return {
            "mission_id": self.mission_id,
            "agent_id": self.agent_id,
            "target_type": self.target_type,
            "target_name": self.target_name,
            "task_goal": self.task_goal,
            "search_pattern": self.search_pattern,
            "status": self.status,
            "elapsed_s": self.elapsed_s,
            "frames_analyzed": self.frames_analyzed,
            "observations_pushed": self.observations_pushed,
            "detections": self.detections[-20:],  # last 20 to avoid huge payloads
            "match_result": self.match_result,
            "error": self.error,
        }


# Active missions tracker
_active_missions: dict[str, SearchMission] = {}
# Active asyncio tasks (for cancellation on shutdown)
_active_tasks: dict[str, asyncio.Task] = {}

# Latest annotated JPEG per agent (for stream overlay)
_latest_annotated: dict[str, bytes] = {}
# Latest YOLO detection results per agent (for frontend canvas overlay)
_latest_detections: dict[str, list] = {}
# Event to notify stream subscribers when a new annotated frame is available
_frame_events: dict[str, asyncio.Event] = {}


async def _grab_frame_from_stream(host: str, port: int = CAMERA_PORT) -> Optional[bytes]:
    """Grab a single JPEG frame from Pi's MJPEG stream (remote_stream.py :9000)."""
    url = f"http://{host}:{port}/mjpg"
    try:
        async with httpx.AsyncClient(timeout=STREAM_READ_TIMEOUT) as client:
            async with client.stream("GET", url) as resp:
                buffer = b""
                async for chunk in resp.aiter_bytes(chunk_size=4096):
                    buffer += chunk
                    frame = grab_mjpeg_frame(buffer)
                    if frame:
                        return frame
                    if len(buffer) > 500_000:
                        buffer = buffer[-100_000:]
    except Exception as e:
        logger.debug(f"Frame grab failed from {host}:{port}: {e}")
    return None


async def grab_single_frame(host: str, port: int = CAMERA_PORT) -> Optional[bytes]:
    """Grab a single JPEG frame from Pi's camera (remote_stream.py :9000/photo)."""
    url = f"http://{host}:{port}/photo"
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return resp.content
    except Exception as e:
        logger.debug(f"Single frame grab failed from {host}:{port}: {e}")
    return None


def _detect_in_frame(frame: bytes, target_type: str, target_name: str = "",
                     threshold: float = 0.7, yolo_result: dict = None) -> list[dict]:
    """Run detection on a single frame. Returns list of detections.

    Each detection: {"label": str, "confidence": float, "bbox": ..., "source": str}
    If yolo_result is provided, reuse it instead of running YOLO again.
    """
    results = []

    if target_type == "face":
        from .face_registry import face_registry
        if target_name:
            # Looking for a specific person
            matches = face_registry.match(frame, threshold=threshold)
            for m in matches:
                results.append({
                    "label": f"face:{m['name']}",
                    "confidence": m["similarity"],
                    "bbox": m.get("bbox"),
                    "source": "central_face_id",
                    "is_target": m["name"].lower() == target_name.lower(),
                })
        else:
            # Looking for any face
            matches = face_registry.match(frame, threshold=threshold)
            if matches:
                for m in matches:
                    results.append({
                        "label": f"face:{m['name']}",
                        "confidence": m["similarity"],
                        "bbox": m.get("bbox"),
                        "source": "central_face_id",
                        "is_target": True,
                    })
            else:
                # Check if there are unrecognized faces
                from .face_registry import detect_and_embed_all
                all_faces = detect_and_embed_all(frame)
                for f in all_faces:
                    results.append({
                        "label": "face:unknown",
                        "confidence": f["confidence"],
                        "bbox": f["bbox"],
                        "source": "central_face_detect",
                        "is_target": True,  # any face counts
                    })

    elif target_type in ("object", "any"):
        yr = yolo_result or detect_frame(frame, conf_threshold=threshold)
        for d in yr.get("detections", []):
            results.append({
                "label": d["label"],
                "confidence": d["confidence"],
                "bbox": d.get("bbox"),
                "source": "central_yolo",
                "is_target": True,
            })

    elif target_type == "color":
        yr = yolo_result or detect_frame(frame, conf_threshold=threshold)
        for d in yr.get("detections", []):
            results.append({
                "label": d["label"],
                "confidence": d["confidence"],
                "bbox": d.get("bbox"),
                "source": "central_yolo",
                "is_target": True,
            })

    elif target_type == "qr_code":
        try:
            import cv2
            import numpy as np
            nparr = np.frombuffer(frame, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is not None:
                detector = cv2.QRCodeDetector()
                data, points, _ = detector.detectAndDecode(img)
                if data:
                    results.append({
                        "label": f"qr_code:{data}",
                        "confidence": 1.0,
                        "bbox": points.tolist() if points is not None else None,
                        "source": "central_qr",
                        "is_target": True,
                    })
        except Exception as e:
            logger.debug(f"QR detection failed: {e}")

    else:
        yr = yolo_result or detect_frame(frame, conf_threshold=threshold)
        for d in yr.get("detections", []):
            results.append({
                "label": d["label"],
                "confidence": d["confidence"],
                "bbox": d.get("bbox"),
                "source": "central_yolo",
                "is_target": True,
            })

    return results


async def _push_observation(
    mission: SearchMission,
    detections: list[dict],
    status: str = "searching",
    reason: str = "",
):
    """Push detection results to Pi as observations (fire-and-forget).

    status:
      - "searching": still looking, more observations may follow
      - "finished": mission ended, this is the final observation — Pi should make final decision

    reason (only when status="finished"):
      - "timeout": Central ran out of time
      - "cancelled": user cancelled the mission
      - "completed": Pi signaled completion (echoed back for confirmation)
    """
    url = f"http://{mission.host}:{mission.port}/observations"
    central_ip = _get_central_ip()
    callback_url = f"http://{central_ip}:{GATEWAY_PORT}/api/mission/{mission.mission_id}/complete"
    payload = {
        "mission_id": mission.mission_id,
        "task_goal": mission.task_goal,
        "target_type": mission.target_type,
        "target_name": mission.target_name,
        "status": status,
        "detections": detections,
        "frame_number": mission.frames_analyzed,
        "elapsed_s": mission.elapsed_s,
        "callback_url": callback_url,
        "report_all": mission.report_all,
    }
    if reason:
        payload["reason"] = reason
    try:
        async with httpx.AsyncClient(timeout=3) as client:
            await client.post(url, json=payload)
        mission.observations_pushed += 1
        logger.debug(
            f"Mission {mission.mission_id}: pushed observation "
            f"(status={status}, {len(detections)} detections)"
        )
    except Exception as e:
        logger.debug(f"Observation push failed to {mission.host}:{mission.port}: {e}")


async def run_search_mission(mission: SearchMission) -> dict:
    """Execute a search mission with Central-side detection.

    1. Send patrol command to Pi (with task_goal)
    2. Continuously pull frames and run detection
    3. Push observations to Pi — Pi decides what to do
    4. Keep watching until Pi signals done, timeout, or cancel
    """
    _active_missions[mission.mission_id] = mission
    _active_tasks[mission.mission_id] = asyncio.current_task()
    mission.start_time = time.time()
    mission.status = "searching"
    client = A2AClient()

    try:
        # Step 1: Send mission registration to Pi
        patrol_task = None
        is_stationary = mission.search_pattern == "stationary"
        central_ip = _get_central_ip()
        callback_url = f"http://{central_ip}:{GATEWAY_PORT}/api/mission/{mission.mission_id}/complete"

        if not is_stationary:
            patrol_metadata = {
                "steps": [{
                    "task_type": "agent",
                    "target_type": mission.target_type,
                    "target_name": mission.target_name,
                    "search_pattern": mission.search_pattern,
                    "action": "none",
                    "description": "Patrol",
                }],
                "total_steps": 1,
                "central_detection": True,
                "search_pattern": mission.search_pattern,
                "task_goal": mission.task_goal,
                "mission_id": mission.mission_id,
                "callback_url": callback_url,
                "report_all": mission.report_all,
            }

            logger.info(
                f"Mission {mission.mission_id}: patrol on {mission.agent_id}, "
                f"goal='{mission.task_goal}'"
            )

            patrol_task = asyncio.create_task(
                client.send_task(mission.host, mission.port,
                                 "Patrol", patrol_metadata)
            )
            await asyncio.sleep(1.0)
        else:
            # Stationary detect: register mission on Pi so it knows observations are coming
            detect_metadata = {
                "steps": [],
                "total_steps": 0,
                "central_detection": True,
                "task_goal": mission.task_goal,
                "mission_id": mission.mission_id,
                "callback_url": callback_url,
                "report_all": mission.report_all,
            }

            logger.info(
                f"Mission {mission.mission_id}: stationary detect on {mission.agent_id}, "
                f"goal='{mission.task_goal}'"
            )

            await client.send_task(
                mission.host, mission.port,
                f"Central detection mission started (goal: {mission.task_goal})",
                detect_metadata,
            )

        # Step 2: Continuously analyze frames and push observations
        timeout = MISSION_TIMEOUT_STATIONARY if is_stationary else MISSION_TIMEOUT_PATROL
        stream_url = f"http://{mission.host}:{CAMERA_PORT}/mjpg"

        async with httpx.AsyncClient(timeout=httpx.Timeout(
            connect=5, read=10, write=5, pool=5
        )) as stream_client:
          while not mission.is_cancelled and not mission.is_completed_by_pi:
            if time.time() - mission.start_time > timeout:
                mission.status = "failed"
                mission.error = "Mission timeout"
                logger.warning(f"Mission {mission.mission_id}: timeout after {timeout}s")
                break

            try:
                async with stream_client.stream("GET", stream_url) as resp:
                    buf = b""
                    async for chunk in resp.aiter_bytes(chunk_size=4096):
                        if mission.is_cancelled or mission.is_completed_by_pi:
                            break
                        if time.time() - mission.start_time > timeout:
                            break

                        buf += chunk
                        frame = grab_mjpeg_frame(buf)
                        if frame is None:
                            if len(buf) > 500_000:
                                buf = buf[-100_000:]
                            continue
                        buf = buf[buf.find(b'\xff\xd9') + 2:]

                        mission.frames_analyzed += 1

                        # Run YOLO in thread pool to avoid blocking the event loop
                        yolo_result = await asyncio.to_thread(
                            detect_frame, frame, conf_threshold=mission.threshold
                        )
                        annotated = yolo_result.get("annotated_jpeg")
                        if annotated:
                            _latest_annotated[mission.agent_id] = annotated
                        # Cache detection bbox data for frontend overlay
                        _latest_detections[mission.agent_id] = {
                            "detections": yolo_result.get("detections", []),
                            "image_width": yolo_result.get("image_width", 640),
                            "image_height": yolo_result.get("image_height", 480),
                        }
                        # Notify stream subscribers
                        evt = _frame_events.get(mission.agent_id)
                        if evt:
                            evt.set()

                        # Run detection in thread pool
                        detections = await asyncio.to_thread(
                            _detect_in_frame,
                            frame, mission.target_type, mission.target_name,
                            mission.threshold, yolo_result,
                        )

                        # Accumulate detections
                        for d in detections:
                            mission.detections.append(d)

                        # Record first target match
                        if mission.match_result is None:
                            target_hit = next(
                                (d for d in detections if d.get("is_target")), None
                            )
                            if target_hit:
                                mission.match_result = target_hit
                                logger.info(
                                    f"Mission {mission.mission_id}: first target match: "
                                    f"'{target_hit['label']}' "
                                    f"(confidence={target_hit['confidence']})"
                                )

                        # Push observations to Pi (throttled)
                        if mission.report_all:
                            push_detections = detections
                        else:
                            push_detections = [
                                d for d in detections if d.get("is_target")
                            ]

                        if push_detections:
                            now = time.time()
                            if now - mission._last_push_time >= OBSERVATION_PUSH_INTERVAL:
                                await _push_observation(
                                    mission, push_detections, status="searching"
                                )
                                mission._last_push_time = now

                        # Log progress periodically
                        if mission.frames_analyzed % 10 == 0:
                            logger.info(
                                f"Mission {mission.mission_id}: "
                                f"{mission.frames_analyzed} frames, "
                                f"{mission.elapsed_s}s, "
                                f"{len(mission.detections)} detections, "
                                f"{mission.observations_pushed} pushes"
                            )
            except Exception as e:
                logger.debug(f"Stream read error: {e}")
                await asyncio.sleep(1)

        # Mission ended — determine reason
        if mission.is_completed_by_pi:
            mission.status = "completed"
            finish_reason = "completed"
            logger.info(f"Mission {mission.mission_id}: completed (Pi signaled done)")
        elif mission.is_cancelled:
            mission.status = "cancelled"
            finish_reason = "cancelled"
            logger.info(f"Mission {mission.mission_id}: cancelled")
        elif is_stationary and mission.report_all:
            # Stationary report tasks: timeout is the normal end condition
            mission.status = "completed"
            finish_reason = "completed"
            logger.info(f"Mission {mission.mission_id}: completed (stationary report finished)")
        else:
            # timeout
            finish_reason = "timeout"

        # Push final observation so Pi knows the mission ended
        # Pi uses this for "otherwise" logic (e.g. "if no face found, sit down")
        if finish_reason != "completed":
            await _push_observation(
                mission, mission.detections[-10:],
                status="finished", reason=finish_reason,
            )

        # Stop patrol if still running
        if not is_stationary:
            stop_metadata = {
                "steps": [{"task_type": "direct_control", "action": "stop",
                            "description": "Mission ended, stop"}],
                "total_steps": 1,
                "interrupt_current": True,
            }
            await client.send_task(mission.host, mission.port, "Stop", stop_metadata)

        if patrol_task and not patrol_task.done():
            patrol_task.cancel()

        return mission.to_dict()

    except asyncio.CancelledError:
        mission.status = "cancelled"
        mission.error = "Server shutting down"
        logger.info(f"Mission {mission.mission_id}: cancelled (server shutdown)")
        return mission.to_dict()

    except Exception as e:
        mission.status = "failed"
        mission.error = str(e)
        logger.error(f"Mission {mission.mission_id} failed: {e}")
        return mission.to_dict()

    finally:
        _active_missions.pop(mission.mission_id, None)
        _active_tasks.pop(mission.mission_id, None)
        _latest_annotated.pop(mission.agent_id, None)


def get_active_missions() -> list[dict]:
    """Get all active missions."""
    return [m.to_dict() for m in _active_missions.values()]


def has_active_mission(agent_id: str) -> bool:
    """Check if a specific agent has an active detection mission."""
    return any(m.agent_id == agent_id for m in _active_missions.values())


def get_latest_annotated_frame(agent_id: str) -> Optional[bytes]:
    """Get the latest YOLO-annotated frame for an agent (produced by active mission)."""
    return _latest_annotated.get(agent_id)


async def wait_for_new_frame(agent_id: str, timeout: float = 1.0) -> Optional[bytes]:
    """Wait until a new annotated frame is available (event-driven, no polling)."""
    if agent_id not in _frame_events:
        _frame_events[agent_id] = asyncio.Event()
    evt = _frame_events[agent_id]
    evt.clear()
    try:
        await asyncio.wait_for(evt.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        pass
    return _latest_annotated.get(agent_id)


async def wait_for_new_detections(agent_id: str, timeout: float = 1.0) -> Optional[dict]:
    """Wait until new detection results are available (event-driven)."""
    if agent_id not in _frame_events:
        _frame_events[agent_id] = asyncio.Event()
    evt = _frame_events[agent_id]
    evt.clear()
    try:
        await asyncio.wait_for(evt.wait(), timeout=timeout)
    except asyncio.TimeoutError:
        pass
    return _latest_detections.get(agent_id)


def cancel_mission(mission_id: str) -> bool:
    """Cancel an active mission."""
    mission = _active_missions.get(mission_id)
    if mission:
        mission.cancel()
        return True
    return False


def complete_mission(mission_id: str) -> bool:
    """Mark a mission as completed (called by Pi via API)."""
    mission = _active_missions.get(mission_id)
    if mission:
        mission.complete()
        return True
    return False


def cancel_all_missions():
    """Cancel all active missions (called on server shutdown)."""
    count = len(_active_tasks)
    for task in _active_tasks.values():
        task.cancel()
    logger.info(f"Cancelled {count} active mission tasks")
