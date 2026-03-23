"""
LangGraph-based Planner for PiCrawler Multi-Agent System.

Architecture follows AgenticNetwork's pattern:
- Intent Guard: reject irrelevant requests
- LLM Agent Selection: read agent cards and pick best agents
- Rule-based routing: single/parallel/sequential
- Reflection: LLM-based result verification with replan support
- Summarize: merge multi-agent results
"""

import asyncio
import json
import logging
from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from .a2a_client import A2AClient
from .discovery import AgentDiscovery
from .llm_config import create_llm
from .detection_memory import detection_memory

logger = logging.getLogger(__name__)

MAX_REPLANS = 3

# ---------------------------------------------------------------------------
# Discovery cache: avoid re-fetching agents, cards, and capabilities every request
# ---------------------------------------------------------------------------
_discovery_cache: list[dict] = []
_discovery_cache_time: float = 0
_DISCOVERY_CACHE_TTL = 30  # seconds


async def _cached_discover() -> list[dict]:
    """Return online agents with cards and capabilities, cached for 30s."""
    global _discovery_cache, _discovery_cache_time
    import time

    now = time.time()
    if _discovery_cache and (now - _discovery_cache_time) < _DISCOVERY_CACHE_TTL:
        return _discovery_cache

    discovery = AgentDiscovery()
    online = await discovery.get_online_agents()
    for agent in (online or []):
        card, caps = await asyncio.gather(
            discovery.get_agent_card(agent["host"], agent["port"]),
            discovery.get_capabilities(agent["host"], agent["port"]),
        )
        if card:
            agent["card"] = card
        if caps:
            agent["capabilities"] = caps

    if online:
        _discovery_cache = online
        _discovery_cache_time = now
        logger.info(f"Discovery cache refreshed: {len(online)} agent(s)")

    return online or []


# ---------------------------------------------------------------------------
# Structured Outputs (following AgenticNetwork's pattern)
# ---------------------------------------------------------------------------

class AgentSelection(BaseModel):
    """LLM-based agent selection using agent descriptions."""
    selected_agent_ids: List[str] = Field(
        description="List of agent IDs selected, ordered by relevance"
    )
    reasoning: str = Field(description="Brief explanation of why these agents were selected")
    confidence: float = Field(description="Confidence score between 0.0 and 1.0")


class Step(BaseModel):
    """A single task step. Two modes:
    - Execute Mode: task_type=direct_control, Pi executes directly
    - Agent Mode: task_type=agent, Central detects + Pi's LLM decides actions"""
    task_type: str = Field(description="direct_control or agent")
    target_type: str = Field(default="none", description="face, color, qr_code, object, any, or none")
    search_pattern: str = Field(default="stationary", description="'stationary' (stay in place) or 'patrol' (move while detecting)")
    action: str = Field(default="none", description="Control action from the robot's supported actions list, or 'none'")
    description: str = Field(description="One-line description")
    target_name: str = Field(default="", description="For face search: specific person name to find")
    report_all: bool = Field(default=False, description="True if task is observe/report with no specific action (wave/dance/sit). False if task has conditional actions.")


class TaskIntent(BaseModel):
    """Parsed user intent with integrated guard check.
    Conditional logic (if found wave, otherwise sit) is NOT parsed here —
    it's passed as natural language in task_goal for Pi's LLM to interpret."""
    is_valid_task: bool = Field(description="False if prompt is completely unrelated to robot control (e.g. 'write a poem')")
    rejection_reason: str = Field(default="", description="If is_valid_task=false, brief reason why")
    steps: List[Step] = Field(description="Task step (exactly one). Empty if is_valid_task=false")
    urgency: str = Field(description="low / medium / high")
    multi_agent: bool = Field(description="Whether the task benefits from multiple robots")



# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

class PlannerState(TypedDict, total=False):
    # Input
    prompt: str
    strategy: str  # single / parallel / sequential (user override)

    # Iteration
    iteration: int
    start_time: float

    # LLM analysis
    intent: dict
    error: Optional[str]

    # Discovery & routing
    online_agents: list[dict]
    selected_agents: list[dict]

    # Execution
    agent_results: list[dict]
    spatial_memory: dict  # aggregated spatial coverage from agents {agent_id: {cells_visited, unique_labels, ...}}

    # Reflection
    verification_status: str  # PASS / FAIL
    verification_recommendation: str  # success / replan

    # Output
    summary: str
    messages: list


# ---------------------------------------------------------------------------
# Node: Guard + Parse + Discover (all three run in parallel)
# ---------------------------------------------------------------------------


_PARSE_PROMPT = (
    "You are a task planner for a multi-robot spider (PiCrawler) system.\n\n"
    "FIRST: check if the request is related to robot control. If NOT (e.g. 'write a poem',\n"
    "'what is the weather'), set is_valid_task=false with a rejection_reason and empty steps.\n\n"
    "If valid, classify into ONE step. There are TWO modes:\n\n"
    "═══════════════════════════════════════════════\n"
    "MODE 1: EXECUTE MODE (task_type = direct_control)\n"
    "═══════════════════════════════════════════════\n"
    "Pure movement / posture / gesture commands. No detection involved.\n"
    "Output EXACTLY ONE step. The robot's own LLM will decompose\n"
    "composite commands (e.g. 'wave then dance') into individual actions.\n"
    "  action: 'none' (robot's LLM decides the actions)\n"
    "  target_type: none, search_pattern: stationary\n\n"
    "═══════════════════════════════════════════════\n"
    "MODE 2: AGENT MODE (task_type = agent)\n"
    "═══════════════════════════════════════════════\n"
    "Central watches the camera and pushes observations to the robot.\n"
    "The robot's own AI decides ALL actions (stand_up, wave, sit_down, etc.)\n"
    "based on the full user prompt. You output ONLY ONE step.\n\n"
    "  target_type:\n"
    "    face — face recognition (use ONLY for 'detect faces' or 'find [name]')\n"
    "    object — YOLO object detection (use for 'detect person/people/cat/car/...')\n"
    "  search_pattern:\n"
    "    stationary — robot stays in place and detects\n"
    "    patrol — robot moves while detecting\n"
    "  target_name: (optional, for finding a specific person)\n\n"
    "═══════════════════════════════════════════════\n"
    "CRITICAL RULES\n"
    "═══════════════════════════════════════════════\n\n"
    "1. NEVER mix direct_control with agent.\n"
    "   If the request involves detection, output ONLY the agent step.\n\n"
    "2. Conditional logic (if/then/else) is NOT parsed.\n"
    "   The full user prompt is forwarded to the robot AI as 'task_goal'.\n\n"
    "3. ALWAYS output exactly ONE step. Never decompose into multiple steps.\n\n"
    "4. report_all (Agent Mode only):\n"
    "   true — observe/report only, false — has conditional actions.\n\n"
    "5. 'person' / 'people' → target_type: 'object' (YOLO), NOT 'face'.\n"
    "   'face' / 'faces' → target_type: 'face' (face recognition).\n\n"
    "═══════════════════════════════════════════════\n"
    "EXAMPLES\n"
    "═══════════════════════════════════════════════\n\n"
    "  Rejected: 'Write me a poem' → is_valid_task=false, steps=[]\n\n"
    "  Execute Mode (always 1 step):\n"
    "  'Wave then dance' → is_valid_task=true, steps=[{task_type: 'direct_control', action: 'none'}]\n\n"
    "  Agent Mode (always 1 step):\n"
    "  'Detect person, if found wave' → is_valid_task=true, steps=[{task_type: 'agent', target_type: 'object', search_pattern: 'stationary', report_all: false}]\n"
    "  'Patrol and report all detections' → is_valid_task=true, steps=[{task_type: 'agent', target_type: 'any', search_pattern: 'patrol', report_all: true}]\n"
    "  'Find John' → is_valid_task=true, steps=[{task_type: 'agent', target_type: 'face', target_name: 'John', search_pattern: 'patrol', report_all: false}]"
)


def _build_parse_prompt(online_agents: list[dict]) -> str:
    """Build parse prompt, injecting actual capabilities from discovered agents."""
    # Collect capabilities from all online agents
    all_actions = set()
    all_target_types = set()
    has_caps = False

    for agent in online_agents:
        caps = agent.get("capabilities")
        if not caps:
            continue
        has_caps = True
        for a in caps.get("actions", []):
            name = a if isinstance(a, str) else a.get("name", "")
            if name:
                all_actions.add(name)
        for dt in caps.get("detect_types", caps.get("target_types", [])):
            name = dt if isinstance(dt, str) else dt.get("name", "")
            if name:
                all_target_types.add(name)

    if not has_caps:
        # No capabilities available — use the static prompt
        return _PARSE_PROMPT

    # Build dynamic sections
    actions_str = ", ".join(sorted(all_actions)) if all_actions else "forward, backward, turn_left, turn_right, stand_up, sit_down, stop, push_up, wave, look_left, look_right, look_up, look_down, dance"
    targets_str = ", ".join(sorted(all_target_types)) if all_target_types else "face, color, qr_code, object, any"

    logger.info(f"Building parse prompt with capabilities: actions=[{actions_str}], targets=[{targets_str}]")

    return (
        "You are a task planner for a multi-robot spider (PiCrawler) system.\n\n"
        "FIRST: check if the request is related to robot control. If NOT (e.g. 'write a poem',\n"
        "'what is the weather'), set is_valid_task=false with a rejection_reason and empty steps.\n\n"
        "If valid, classify into ONE step. There are TWO modes:\n\n"
        "═══════════════════════════════════════════════\n"
        "MODE 1: EXECUTE MODE (task_type = direct_control)\n"
        "═══════════════════════════════════════════════\n"
        "Pure movement / posture / gesture commands. No detection involved.\n"
        "Output EXACTLY ONE step. The robot's own LLM will decompose\n"
        "composite commands (e.g. 'wave then dance') into individual actions.\n"
        f"  Supported actions on robot: {actions_str}\n"
        "  action: 'none' (robot's LLM decides the actions)\n"
        "  target_type: none, search_pattern: stationary\n\n"
        "═══════════════════════════════════════════════\n"
        "MODE 2: AGENT MODE (task_type = agent)\n"
        "═══════════════════════════════════════════════\n"
        "Central watches the camera and pushes observations to the robot.\n"
        "The robot's own AI decides ALL actions based on the full user prompt.\n\n"
        "  target_type:\n"
        "    face — face recognition (use ONLY for 'detect faces' or 'find [name]')\n"
        "    object — YOLO object detection (use for 'detect person/people/cat/car/...')\n"
        "    color — color detection\n"
        "    qr_code — QR code scanning\n"
        "    any — detect everything\n"
        f"    (supported: {targets_str})\n"
        "  search_pattern:\n"
        "    stationary — robot stays in place and detects\n"
        "    patrol — robot moves while detecting\n"
        "  target_name: (optional, for finding a specific person)\n\n"
        "═══════════════════════════════════════════════\n"
        "CRITICAL RULES\n"
        "═══════════════════════════════════════════════\n\n"
        "1. NEVER mix direct_control with agent.\n"
        "   If the request involves detection, output ONLY the agent step.\n\n"
        "2. Conditional logic (if/then/else) is NOT parsed.\n"
        "   The full user prompt is forwarded to the robot AI as 'task_goal'.\n\n"
        "3. ALWAYS output exactly ONE step. Never decompose into multiple steps.\n\n"
        "4. report_all (Agent Mode only):\n"
        "   true — observe/report only, false — has conditional actions.\n\n"
        "5. 'person' / 'people' → target_type: 'object' (YOLO), NOT 'face'.\n"
        "   'face' / 'faces' → target_type: 'face' (face recognition).\n\n"
        "═══════════════════════════════════════════════\n"
        "EXAMPLES\n"
        "═══════════════════════════════════════════════\n\n"
        "  Rejected: 'Write me a poem' → is_valid_task=false, steps=[]\n\n"
        "  Execute Mode (always 1 step):\n"
        "  'Wave then dance' → is_valid_task=true, steps=[{task_type: 'direct_control', action: 'none'}]\n\n"
        "  Agent Mode (always 1 step):\n"
        "  'Detect person, if found wave' → is_valid_task=true, steps=[{task_type: 'agent', target_type: 'object', search_pattern: 'stationary', report_all: false}]\n"
        "  'Patrol and report all detections' → is_valid_task=true, steps=[{task_type: 'agent', target_type: 'any', search_pattern: 'patrol', report_all: true}]\n"
        "  'Find John' → is_valid_task=true, steps=[{task_type: 'agent', target_type: 'face', target_name: 'John', search_pattern: 'patrol', report_all: false}]"
    )


async def parse_and_discover(state: PlannerState) -> dict:
    """Combined node: runs parse (with integrated guard) and agent discovery.
    Single LLM call handles both intent classification and guard.
    Discovery results are cached for 30s."""
    messages_log = state.get("messages", [])

    if state.get("iteration", 1) > 1:
        # On replan iterations, only re-discover (intent already parsed)
        online = await _cached_discover()
        if not online:
            messages_log.append(AIMessage(content="Discovery: no agents online"))
            return {"online_agents": [], "error": "No agents are online", "messages": messages_log}
        messages_log.append(AIMessage(content=f"Discovery: {len(online)} agents online"))
        return {"online_agents": online, "messages": messages_log}

    prompt = state["prompt"]

    # Cached discovery — avoids redundant health checks / card fetches
    online_agents = await _cached_discover()

    # Single LLM call: guard + parse combined
    parse_prompt = _build_parse_prompt(online_agents)

    try:
        intent_llm = create_llm().with_structured_output(TaskIntent, strict=True)
        parse_result = await intent_llm.ainvoke([
            SystemMessage(content=parse_prompt),
            HumanMessage(content=prompt),
        ])
    except Exception as e:
        logger.warning(f"LLM parse failed: {e}, using fallback")
        parse_result = None

    # 1. Process parse result (includes guard check)
    if parse_result is None:
        intent = _fallback_intent(prompt)
        step_descs = [f"{s['task_type']}:{s.get('action','') or s.get('target_type','')}" for s in intent['steps']]
        messages_log.append(AIMessage(content=f"Parse (fallback): {len(intent['steps'])} steps [{', '.join(step_descs)}]"))
    else:
        # Guard check integrated into parse result
        if not parse_result.is_valid_task:
            reason = parse_result.rejection_reason or "Not a robot task"
            logger.info(f"Parse rejected: {reason}")
            messages_log.append(AIMessage(content=f"Rejected: {reason}"))
            return {
                "error": f"NOT_VALID_TASK: {reason}",
                "messages": messages_log,
            }
        intent = parse_result.model_dump()
        step_descs = [f"{s['task_type']}:{s.get('action','') or s.get('target_type','')}" for s in intent['steps']]
        messages_log.append(AIMessage(content=f"Parse: {', '.join(step_descs)}, multi={intent['multi_agent']}"))
        logger.info(f"Parsed intent: {intent}")

    # 2. Process discovery
    if not online_agents:
        messages_log.append(AIMessage(content="Discovery: no agents online"))
        return {"intent": intent, "online_agents": [], "error": "No agents are online", "messages": messages_log}

    logger.info(f"Discovered {len(online_agents)} online agents: {[a['id'] for a in online_agents]}")
    messages_log.append(AIMessage(content=f"Discovery: {len(online_agents)} agents online"))

    return {"intent": intent, "online_agents": online_agents, "messages": messages_log}




def _fallback_intent(prompt: str) -> dict:
    """Fallback keyword-based intent classification.
    Always outputs exactly ONE step — Pi's LLM handles action decomposition."""
    p = prompt.lower()

    _DIRECT_KEYWORDS = [
        "forward", "go ahead", "move forward", "advance",
        "backward", "go back", "move back", "reverse", "retreat",
        "turn left", "turn right", "rotate",
        "stand up", "get up", "rise",
        "sit down", "crouch", "lower",
        "stop", "halt", "freeze",
        "push up", "pushup", "push-up",
        "wave", "say hi", "say hello", "greet",
        "look left", "look right", "look up", "look down",
        "dance", "dancing",
    ]

    # Check if it's a direct control command
    is_direct = any(kw in p for kw in _DIRECT_KEYWORDS)

    # Check if it involves detection (agent mode)
    is_detection = any(kw in p for kw in [
        "detect", "search", "find", "patrol", "scan", "look for",
    ])

    if is_direct and not is_detection:
        # Direct control — single step, Pi's LLM decomposes
        return {
            "steps": [{
                "task_type": "direct_control",
                "target_type": "none",
                "search_pattern": "none",
                "action": "none",
                "description": prompt,
            }],
            "urgency": "medium",
            "multi_agent": False,
        }

    # Agent mode — determine target and search pattern
    if any(kw in p for kw in ["face", "faces"]):
        target = "face"
    elif any(kw in p for kw in ["person", "people", "human"]):
        target = "object"
    elif any(kw in p for kw in ["red", "blue", "green", "color", "colour"]):
        target = "color"
    elif any(kw in p for kw in ["qr", "barcode", "code"]):
        target = "qr_code"
    else:
        target = "any"

    if any(kw in p for kw in ["detect", "look", "observe"]):
        pattern = "stationary"
    else:
        pattern = "patrol"

    is_report = any(kw in p for kw in ["report", "observe", "what do you see", "look around"])

    return {
        "steps": [{
            "task_type": "agent",
            "target_type": target,
            "search_pattern": pattern,
            "action": "none",
            "description": prompt,
            "report_all": is_report,
        }],
        "urgency": "medium",
        "multi_agent": True,
    }



# ---------------------------------------------------------------------------
# Node: Route Task (LLM agent selection + rule-based strategy)
# ---------------------------------------------------------------------------

async def route_task(state: PlannerState) -> dict:
    """
    Two-step routing:
    1. LLM selects which agents based on agent cards (if multiple online)
    2. Rule-based strategy decision (single/parallel/sequential)
    """
    online = state.get("online_agents", [])
    intent = state.get("intent", {})
    strategy = state.get("strategy", "")
    iteration = state.get("iteration", 1)
    messages_log = state.get("messages", [])

    if not online:
        return {"selected_agents": [], "error": "No agents available", "messages": messages_log}

    # --- Step 1: LLM agent selection (if multiple agents have cards) ---
    selected = online  # default: use all
    if len(online) > 1:
        try:
            catalog = _build_agent_catalog(online)
            if catalog:
                selection_llm = create_llm().with_structured_output(AgentSelection, strict=True)
                sys_msg = SystemMessage(content=f"""You are an intelligent agent router for a PiCrawler robot fleet.

Given a patrol/search task, select the most suitable agent(s) from the available catalog.

Available Agents:
{catalog}

INSTRUCTIONS:
- Select agents most relevant to the task
- Order by relevance (most relevant first)
- Consider each agent's description, skills, and status
- Return agent IDs exactly as listed above""")

                user_msg = HumanMessage(content=f"Task: {state['prompt']}\nTarget: {intent.get('target_type', 'unknown')}")
                result = await selection_llm.ainvoke([sys_msg, user_msg])

                # Filter to selected IDs
                selected_ids = set(result.selected_agent_ids)
                llm_selected = [a for a in online if a["id"] in selected_ids]
                if llm_selected:
                    selected = llm_selected
                    messages_log.append(AIMessage(
                        content=f"LLM selected {len(selected)} agents: {[a['id'] for a in selected]} - {result.reasoning}"
                    ))
                    logger.info(f"LLM selected agents: {[a['id'] for a in selected]}")

        except Exception as e:
            logger.warning(f"LLM agent selection failed: {e}, using all agents")
            messages_log.append(AIMessage(content="Agent selection: fallback to all agents"))

    # --- Step 2: Rule-based strategy decision ---
    # Composite/direct_control tasks always go single (one robot does all steps)
    steps_list = intent.get("steps", [])
    has_direct_control = any(
        s.get("task_type") == "direct_control" for s in steps_list
    )

    if not strategy:
        if has_direct_control:
            strategy = "single"
        elif iteration > 1:
            strategy = "parallel"
        elif intent.get("multi_agent", True) and len(selected) > 1:
            strategy = "parallel"
        else:
            strategy = "single"

    if strategy == "single":
        selected = [selected[0]]

    reason = {
        "single": "Single agent selected",
        "parallel": f"Parallel execution with {len(selected)} agents",
        "sequential": f"Sequential fallback with {len(selected)} agents",
    }.get(strategy, strategy)

    messages_log.append(AIMessage(content=f"Route: {reason}"))
    return {"selected_agents": selected, "strategy": strategy, "messages": messages_log}


def _build_agent_catalog(agents: list[dict]) -> str:
    """Build text catalog of agents for LLM prompting."""
    lines = []
    for agent in agents:
        card = agent.get("card", {})
        line = f"- agent_id: {agent['id']}\n"
        line += f"  host: {agent['host']}\n"
        line += f"  status: {agent.get('status', 'online')}\n"
        line += f"  mock_mode: {agent.get('mock_mode', 'unknown')}\n"

        if card:
            line += f"  name: {card.get('name', '')}\n"
            line += f"  description: {card.get('description', '')}\n"
            skills = card.get("skills", [])
            for skill in skills:
                if isinstance(skill, dict):
                    line += f"  skill: {skill.get('name', '')} - {skill.get('description', '')}\n"
                    tags = skill.get("tags", [])
                    if tags:
                        line += f"  tags: {', '.join(tags)}\n"

        lines.append(line)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Spatial memory extraction
# ---------------------------------------------------------------------------

def _extract_spatial_memory(results: list[dict]) -> dict:
    """Extract spatial_memory from agent results for multi-agent coordination.
    Returns {agent_id: {cells_visited, total_sightings, unique_labels}}."""
    spatial = {}
    for r in results:
        agent_id = r.get("agent_id", "unknown")
        structured = r.get("structured", {})
        sm = structured.get("spatial_memory")
        if sm:
            spatial[agent_id] = sm
            logger.info(
                f"Spatial memory from {agent_id}: "
                f"cells={sm.get('cells_visited', 0)}, "
                f"labels={sm.get('unique_labels', [])}"
            )
    return spatial


# ---------------------------------------------------------------------------
# Node: Execute Task
# ---------------------------------------------------------------------------

async def execute_task(state: PlannerState) -> dict:
    """Execute task steps. Two modes:
    - agent: Central watches stream + pushes observations, Pi's LLM decides actions
    - direct_control: sent to Pi directly, no LLM
    """
    selected = state.get("selected_agents", [])
    intent = state.get("intent", {})
    prompt = state.get("prompt", "")
    messages_log = state.get("messages", [])

    if not selected:
        return {"agent_results": [], "error": "No agents selected", "messages": messages_log}

    steps = intent.get("steps", [])
    if not steps:
        steps = [{
            "task_type": "agent",
            "target_type": "object",
            "search_pattern": "patrol",
            "action": "none",
            "description": prompt,
        }]

    # Determine execution mode based on step types
    step_types = {s.get("task_type") for s in steps}

    # Agent Mode: Central watches stream, Pi's LLM decides actions
    if "agent" in step_types:
        return await _execute_agent(selected[0], steps, prompt, messages_log)

    # Execute Mode: forward raw prompt to Pi — Pi's LLM decomposes actions
    client = A2AClient()
    metadata = {
        "task_type": "direct_control",
        "prompt": prompt,
    }

    messages_log.append(AIMessage(content=f"Execute: forwarding to Pi for local decomposition: '{prompt}'"))

    strategy = state.get("strategy", "parallel")

    if strategy == "sequential":
        for agent in selected:
            result = await client.send_task(agent["host"], agent["port"], prompt, metadata)
            if result.get("status") == "success":
                result["agent_id"] = agent["id"]
                messages_log.append(AIMessage(content=f"Execute: {agent['id']} succeeded"))
                return {"agent_results": [result], "messages": messages_log}
        return {"agent_results": [], "error": "All sequential agents failed", "messages": messages_log}
    else:
        results = await client.send_task_to_multiple(selected, prompt, metadata)
        success_count = sum(1 for r in results if r.get("status") == "success")
        messages_log.append(AIMessage(content=f"Execute: {success_count}/{len(results)} agents succeeded"))
        if success_count == 0:
            return {"agent_results": results, "error": "ALL_AGENTS_FAILED", "messages": messages_log}
        return {"agent_results": results, "messages": messages_log}


async def _execute_agent(agent: dict, steps: list[dict], task_goal: str, messages_log: list) -> dict:
    """Agent Mode: Central watches stream, pushes observations to Pi.
    Pi's LLM decides ALL actions based on observations + task_goal.
    search_pattern controls whether Pi moves ('patrol') or stays still ('stationary')."""
    import uuid
    from .detection_engine import SearchMission, run_search_mission

    agent_step = next((s for s in steps if s.get("task_type") == "agent"), steps[0])
    target_type = agent_step.get("target_type", "any")
    target_name = agent_step.get("target_name", "")
    search_pattern = agent_step.get("search_pattern", "stationary")
    report_all = agent_step.get("report_all", False)

    mission = SearchMission(
        mission_id=str(uuid.uuid4())[:8],
        agent_id=agent["id"],
        host=agent["host"],
        port=agent["port"],
        target_type=target_type,
        target_name=target_name,
        task_goal=task_goal,
        search_pattern=search_pattern,
        report_all=report_all,
    )

    target_desc = f"'{target_name}'" if target_name else target_type
    mode_desc = "patrol" if search_pattern != "stationary" else "stationary"
    messages_log.append(AIMessage(
        content=f"Agent: {mode_desc} on {agent['id']}, watching for {target_desc} "
                f"(goal: {task_goal})"
    ))
    logger.info(f"Starting agent mission: {mission.mission_id} ({mode_desc})")

    result = await run_search_mission(mission)

    agent_result = {
        "agent_id": agent["id"],
        "status": "success" if result["status"] == "completed" else "error",
        "response": (
            f"Agent {result['status']}: mode={mode_desc}, target={target_desc}, "
            f"frames={result['frames_analyzed']}, elapsed={result['elapsed_s']}s, "
            f"detections={len(result.get('detections', []))}, "
            f"observations_pushed={result.get('observations_pushed', 0)}"
        ),
        "structured": {
            "mission": result,
            "detections": result.get("detections", []),
        },
    }

    if result.get("match_result"):
        agent_result["response"] += f", match={result['match_result']}"

    messages_log.append(AIMessage(content=f"Agent: {result['status']}"))
    return {"agent_results": [agent_result], "messages": messages_log}


# ---------------------------------------------------------------------------
# Node: Reflection (LLM-based result verification)
# ---------------------------------------------------------------------------

async def reflection(state: PlannerState) -> dict:
    """Rule-based reflection: check if any agent succeeded, decide replan.
    No LLM call — just simple success/fail check."""
    results = state.get("agent_results", [])
    iteration = state.get("iteration", 1)
    messages_log = state.get("messages", [])

    if not results or all(r.get("status") == "error" for r in results):
        messages_log.append(AIMessage(content="Reflection: all agents failed, replan"))
        return {
            "verification_status": "FAIL",
            "verification_recommendation": "replan",
            "messages": messages_log,
        }

    # Any success → done
    messages_log.append(AIMessage(content="Reflection: success"))
    return {
        "verification_status": "PASS",
        "verification_recommendation": "success",
        "messages": messages_log,
    }


# ---------------------------------------------------------------------------
# Node: Check Status (decides next action)
# ---------------------------------------------------------------------------

async def check_status(state: PlannerState) -> dict:
    """Check verification and update iteration counter if replanning."""
    status = state.get("verification_status", "FAIL")
    iteration = state.get("iteration", 1)
    messages_log = state.get("messages", [])

    if status == "PASS":
        messages_log.append(AIMessage(content="Status: SUCCESS"))
    elif iteration >= MAX_REPLANS:
        messages_log.append(AIMessage(content=f"Status: MAX_REPLANS ({MAX_REPLANS}) reached"))
    else:
        messages_log.append(AIMessage(content=f"Status: REPLAN (iteration {iteration} -> {iteration + 1})"))

    return {"iteration": iteration + 1, "messages": messages_log}


# ---------------------------------------------------------------------------
# Node: Summarize
# ---------------------------------------------------------------------------

async def summarize(state: PlannerState) -> dict:
    """Combine results from all agents into a summary.
    For search/detect tasks, skip LLM and use lightweight text summary."""
    results = state.get("agent_results", [])
    messages_log = state.get("messages", [])
    iteration = state.get("iteration", 1)
    intent = state.get("intent", {})
    start_time = state.get("start_time", 0)
    total_latency = int((datetime.utcnow().timestamp() - start_time) * 1000) if start_time else 0

    if not results:
        return {"summary": "No results received from any agent."}

    success_results = [r for r in results if r.get("status") == "success"]
    error_results = [r for r in results if r.get("status") == "error"]

    if not success_results:
        error_msgs = "; ".join(r.get("error", "unknown") for r in error_results)
        return {"summary": f"All agents failed: {error_msgs}"}

    agents_text = []
    for r in success_results:
        agents_text.append(f"Agent {r.get('agent_id', 'unknown')}:\n{r.get('response', '')}")
    combined = "\n\n---\n\n".join(agents_text)

    # Lightweight text summary — no LLM call (Pi handles decision-making)
    steps = intent.get("steps", [])
    summary = (
        f"Completed: {len(success_results)} agent(s), "
        f"{len(error_results)} failed.\n\n{combined}"
    )

    # Append spatial coverage info if available
    spatial = state.get("spatial_memory", {})
    if spatial:
        coverage_parts = []
        for agent_id, sm in spatial.items():
            cells = sm.get("cells_visited", 0)
            labels = sm.get("unique_labels", [])
            sightings = sm.get("total_sightings", 0)
            coverage_parts.append(
                f"{agent_id}: {cells} cells covered, {sightings} sightings, labels={labels}"
            )
        summary += f"\n\n[Spatial coverage: {'; '.join(coverage_parts)}]"

    # Append metadata
    summary += f"\n[Iterations: {iteration}, Total latency: {total_latency}ms]"
    messages_log.append(AIMessage(content=f"Summary: generated ({len(success_results)} agents)"))

    # Record to environment memory
    try:
        task_type = steps[0].get("task_type", "unknown") if steps else "unknown"
        target_type = steps[0].get("target_type", "none") if steps else "none"

        for r in success_results:
            structured = r.get("structured", {})
            detections = structured.get("detections", [])
            if detections:
                detection_memory.record_detections(
                    agent_id=r.get("agent_id", "unknown"),
                    task_type=task_type,
                    target_type=target_type,
                    detections=detections,
                )
            detection_memory.record_mission(
                task_id=f"iter-{iteration}",
                agent_id=r.get("agent_id", "unknown"),
                prompt=state.get("prompt", ""),
                task_type=task_type,
                status="success",
                duration_ms=total_latency,
                detection_count=len(detections),
                summary=summary[:500],
            )
    except Exception as e:
        logger.warning(f"Memory recording failed: {e}")

    return {"summary": summary, "messages": messages_log}


# ---------------------------------------------------------------------------
# Node: Handle Error
# ---------------------------------------------------------------------------

async def handle_error(state: PlannerState) -> dict:
    """Handle errors and produce user-friendly message."""
    error = state.get("error", "Unknown")
    messages_log = state.get("messages", [])

    if error.startswith("NOT_VALID_TASK:"):
        reason = error.split(":", 1)[1].strip()
        summary = f"This system is designed for robot patrol and search tasks only. {reason}"
    else:
        summary = f"Task failed: {error}"

    messages_log.append(AIMessage(content=f"Error handled: {error}"))
    return {"summary": summary, "messages": messages_log}


# ---------------------------------------------------------------------------
# Conditional edges
# ---------------------------------------------------------------------------

def after_intent_guard(state: PlannerState) -> Literal["continue", "rejected"]:
    """Check if intent guard rejected the prompt."""
    error = state.get("error", "")
    if error.startswith("NOT_VALID_TASK"):
        return "rejected"
    return "continue"


def after_execute(state: PlannerState) -> Literal["summarize", "reflect"]:
    """After execution, go to reflection only if all agents failed (for replan).
    Otherwise go straight to summarize."""
    results = state.get("agent_results", [])
    if results and any(r.get("status") == "success" for r in results):
        return "summarize"
    return "reflect"


def after_check_status(state: PlannerState) -> Literal["success", "replan", "max_replans", "error"]:
    """Decide what to do after reflection."""
    if state.get("error") and not state.get("agent_results"):
        return "error"

    status = state.get("verification_status", "FAIL")
    iteration = state.get("iteration", 1)

    if status == "PASS":
        return "success"
    elif iteration > MAX_REPLANS:
        return "max_replans"
    else:
        return "replan"


# ---------------------------------------------------------------------------
# Build Graph
# ---------------------------------------------------------------------------

def build_planner_graph():
    """
    Streamlined LangGraph workflow (1 LLM call):

    START -> parse_and_discover -> [rejected: handle_error -> END]
                                -> [continue: route -> execute -> [success: summarize -> END]
                                                                -> [all failed: reflection -> check_status]
                                                                     [replan: parse_and_discover -> ...]
                                                                     [max_replans/success: summarize -> END]

    Only 1 LLM call (parse with integrated guard).
    Reflection is rule-based (no LLM). Summarize is lightweight text (no LLM).
    """
    graph = StateGraph(PlannerState)

    # Nodes
    graph.add_node("parse_and_discover", parse_and_discover)
    graph.add_node("route_task", route_task)
    graph.add_node("execute_task", execute_task)
    graph.add_node("reflection", reflection)
    graph.add_node("check_status", check_status)
    graph.add_node("summarize", summarize)
    graph.add_node("handle_error", handle_error)

    # Edges
    graph.add_edge(START, "parse_and_discover")

    graph.add_conditional_edges("parse_and_discover", after_intent_guard, {
        "continue": "route_task",
        "rejected": "handle_error",
    })

    graph.add_edge("route_task", "execute_task")

    # After execute: success → summarize, all failed → reflection (rule-based replan)
    graph.add_conditional_edges("execute_task", after_execute, {
        "summarize": "summarize",
        "reflect": "reflection",
    })

    graph.add_edge("reflection", "check_status")

    graph.add_conditional_edges("check_status", after_check_status, {
        "success": "summarize",
        "replan": "parse_and_discover",
        "max_replans": "summarize",
        "error": "handle_error",
    })

    graph.add_edge("summarize", END)
    graph.add_edge("handle_error", END)

    return graph.compile()


# Singleton compiled graph
planner_graph = build_planner_graph()


async def run_planner(
    prompt: str,
    strategy: str = "",
    agents: Optional[list[str]] = None,
) -> dict:
    """Run the planner workflow and return final state."""
    initial_state: PlannerState = {
        "prompt": prompt,
        "strategy": strategy,
        "iteration": 1,
        "start_time": datetime.utcnow().timestamp(),
        "messages": [HumanMessage(content=prompt)],
    }

    return await planner_graph.ainvoke(initial_state)
