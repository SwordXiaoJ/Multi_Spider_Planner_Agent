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
# Structured Outputs (following AgenticNetwork's pattern)
# ---------------------------------------------------------------------------

class IntentGuard(BaseModel):
    """Check if user prompt is related to PiCrawler patrol/search tasks."""
    is_valid_task: bool = Field(
        description="True if the prompt is related to robot patrol, search, detection, or surveillance"
    )
    reason: str = Field(description="Brief explanation of the decision")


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
    search_pattern: str = Field(default="stationary", description="stationary, lawnmower, spiral, expanding_square")
    action: str = Field(default="none", description="Control action from the robot's supported actions list, or 'none'")
    description: str = Field(description="One-line description")
    target_name: str = Field(default="", description="For face search: specific person name to find")
    report_all: bool = Field(default=False, description="True if task is observe/report with no specific action (wave/dance/sit). False if task has conditional actions.")


class TaskIntent(BaseModel):
    """Parsed user intent: an ordered list of concrete task steps.
    Conditional logic (if found wave, otherwise sit) is NOT parsed here —
    it's passed as natural language in task_goal for Pi's LLM to interpret."""
    steps: List[Step] = Field(description="Ordered task steps (direct_control or agent)")
    urgency: str = Field(description="low / medium / high")
    multi_agent: bool = Field(description="Whether the task benefits from multiple robots")


class ShouldContinue(BaseModel):
    """Reflection decision: should we replan or accept results."""
    should_continue: bool = Field(description="Whether to replan (true) or accept results (false)")
    reason: str = Field(description="Reason for the decision")
    quality_issue: bool = Field(
        default=False,
        description="True if results quality is poor and retrying may not help"
    )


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

_GUARD_PROMPT = """You are an intent guard for a PiCrawler robot patrol system.

Your job is to determine whether the user's prompt is related to robot tasks.

ACCEPT (is_valid_task=true):
- "Search for people in the building"
- "Patrol the area and look for faces"
- "Detect red objects"
- "Scan for QR codes"
- "Stand up and look around"
- "Go to zone A"
- "Move forward" / "Turn left" / "Go backward" / "Turn right"
- "Stand up" / "Sit down" / "Stop"
- "Do push ups" / "Wave" / "Say hi" / "Dance"
- "Look left" / "Look right" / "Look up" / "Look down"
- Any prompt asking robots to patrol, search, detect, move, or observe
- Any direct movement, posture, or gesture control commands

REJECT (is_valid_task=false):
- "Write me a poem"
- "What is the weather today?"
- "Help me with homework"
- "Tell me a joke"
- Any prompt completely unrelated to robot control or surveillance"""

_PARSE_PROMPT = (
    "You are a task planner for a multi-robot spider (PiCrawler) system.\n\n"
    "Parse the user's request into task steps. There are TWO modes:\n\n"
    "═══════════════════════════════════════════════\n"
    "MODE 1: EXECUTE MODE (task_type = direct_control)\n"
    "═══════════════════════════════════════════════\n"
    "Pure movement / posture / gesture commands. No detection involved.\n"
    "  action: forward, backward, turn_left, turn_right, stand_up, sit_down, stop, "
    "push_up, wave, look_left, look_right, look_up, look_down, dance\n"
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
    "    lawnmower / spiral / expanding_square — robot patrols while detecting\n"
    "  target_name: (optional, for finding a specific person)\n\n"
    "═══════════════════════════════════════════════\n"
    "CRITICAL RULES\n"
    "═══════════════════════════════════════════════\n\n"
    "1. NEVER mix direct_control with agent.\n"
    "   If the request involves detection, output ONLY the agent step.\n"
    "   Any surrounding actions (stand_up, wave, sit_down) are the robot AI's job.\n\n"
    "2. Conditional logic (if/then/else) is NOT parsed.\n"
    "   The full user prompt is forwarded to the robot AI as 'task_goal'.\n\n"
    "3. Multiple direct_control steps are fine: 'wave then dance' → 2 steps.\n\n"
    "4. report_all (Agent Mode only):\n"
    "   true — task is observe/report, no specific action to perform (e.g. 'report what you see')\n"
    "   false — task has conditional actions (e.g. 'if found wave, otherwise sit')\n\n"
    "5. 'person' / 'people' → target_type: 'object' (YOLO), NOT 'face'.\n"
    "   'face' / 'faces' → target_type: 'face' (face recognition).\n\n"
    "═══════════════════════════════════════════════\n"
    "EXAMPLES\n"
    "═══════════════════════════════════════════════\n\n"
    "  Execute Mode:\n"
    "  'Do push ups' → [{task_type: 'direct_control', action: 'push_up'}]\n"
    "  'Wave' → [{task_type: 'direct_control', action: 'wave'}]\n"
    "  'Wave then dance' → [{..action: 'wave'}, {..action: 'dance'}]\n"
    "  'Stand up' → [{task_type: 'direct_control', action: 'stand_up'}]\n\n"
    "  Agent Mode (always exactly 1 step):\n"
    "  'Detect person, if found wave' → [{task_type: 'agent', target_type: 'object', search_pattern: 'stationary', report_all: false}]\n"
    "  'Detect faces, if found wave' → [{task_type: 'agent', target_type: 'face', search_pattern: 'stationary', report_all: false}]\n"
    "  'Detect any objects, report what you see' → [{task_type: 'agent', target_type: 'any', search_pattern: 'stationary', report_all: true}]\n"
    "  'Search for faces' → [{task_type: 'agent', target_type: 'face', search_pattern: 'lawnmower', report_all: false}]\n"
    "  'Patrol the area and report all detections' → [{task_type: 'agent', target_type: 'any', search_pattern: 'lawnmower', report_all: true}]\n"
    "  'Find John' → [{task_type: 'agent', target_type: 'face', target_name: 'John', search_pattern: 'lawnmower', report_all: false}]"
)


def _build_parse_prompt(online_agents: list[dict]) -> str:
    """Build parse prompt, injecting actual capabilities from discovered agents."""
    # Collect capabilities from all online agents
    all_actions = set()
    all_search_patterns = set()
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
        for sp in caps.get("search_patterns", []):
            name = sp if isinstance(sp, str) else sp.get("name", "")
            if name:
                all_search_patterns.add(name)
        for dt in caps.get("detect_types", caps.get("target_types", [])):
            name = dt if isinstance(dt, str) else dt.get("name", "")
            if name:
                all_target_types.add(name)

    if not has_caps:
        # No capabilities available — use the static prompt
        return _PARSE_PROMPT

    # Build dynamic sections
    actions_str = ", ".join(sorted(all_actions)) if all_actions else "forward, backward, turn_left, turn_right, stand_up, sit_down, stop, push_up, wave, look_left, look_right, look_up, look_down, dance"
    patterns_str = ", ".join(sorted(all_search_patterns)) if all_search_patterns else "lawnmower, spiral, expanding_square"
    targets_str = ", ".join(sorted(all_target_types)) if all_target_types else "face, color, qr_code, object, any"

    logger.info(f"Building parse prompt with capabilities: actions=[{actions_str}], patterns=[{patterns_str}], targets=[{targets_str}]")

    return (
        "You are a task planner for a multi-robot spider (PiCrawler) system.\n\n"
        "Parse the user's request into task steps. There are TWO modes:\n\n"
        "═══════════════════════════════════════════════\n"
        "MODE 1: EXECUTE MODE (task_type = direct_control)\n"
        "═══════════════════════════════════════════════\n"
        "Pure movement / posture / gesture commands. No detection involved.\n"
        f"  action: {actions_str}\n"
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
        "    color — color detection\n"
        "    qr_code — QR code scanning\n"
        "    any — detect everything\n"
        f"    (supported: {targets_str})\n"
        "  search_pattern:\n"
        "    stationary — robot stays in place and detects\n"
        f"    {patterns_str} — robot patrols while detecting\n"
        "  target_name: (optional, for finding a specific person)\n\n"
        "═══════════════════════════════════════════════\n"
        "CRITICAL RULES\n"
        "═══════════════════════════════════════════════\n\n"
        "1. NEVER mix direct_control with agent.\n"
        "   If the request involves detection, output ONLY the agent step.\n"
        "   Any surrounding actions (stand_up, wave, sit_down) are the robot AI's job.\n\n"
        "2. Conditional logic (if/then/else) is NOT parsed.\n"
        "   The full user prompt is forwarded to the robot AI as 'task_goal'.\n\n"
        "3. Multiple direct_control steps are fine: 'wave then dance' → 2 steps.\n\n"
        "4. report_all (Agent Mode only):\n"
        "   true — task is observe/report, no specific action to perform (e.g. 'report what you see')\n"
        "   false — task has conditional actions (e.g. 'if found wave, otherwise sit')\n\n"
        "5. 'person' / 'people' → target_type: 'object' (YOLO), NOT 'face'.\n"
        "   'face' / 'faces' → target_type: 'face' (face recognition).\n\n"
        "═══════════════════════════════════════════════\n"
        "EXAMPLES\n"
        "═══════════════════════════════════════════════\n\n"
        "  Execute Mode:\n"
        "  'Do push ups' → [{task_type: 'direct_control', action: 'push_up'}]\n"
        "  'Wave' → [{task_type: 'direct_control', action: 'wave'}]\n"
        "  'Wave then dance' → [{..action: 'wave'}, {..action: 'dance'}]\n"
        "  'Stand up' → [{task_type: 'direct_control', action: 'stand_up'}]\n\n"
        "  Agent Mode (always exactly 1 step):\n"
        "  'Detect person, if found wave' → [{task_type: 'agent', target_type: 'object', search_pattern: 'stationary', report_all: false}]\n"
        "  'Detect faces, if found wave' → [{task_type: 'agent', target_type: 'face', search_pattern: 'stationary', report_all: false}]\n"
        "  'Detect any objects, report what you see' → [{task_type: 'agent', target_type: 'any', search_pattern: 'stationary', report_all: true}]\n"
        "  'Search for faces' → [{task_type: 'agent', target_type: 'face', search_pattern: 'lawnmower', report_all: false}]\n"
        "  'Patrol the area and report all detections' → [{task_type: 'agent', target_type: 'any', search_pattern: 'lawnmower', report_all: true}]\n"
        "  'Find John' → [{task_type: 'agent', target_type: 'face', target_name: 'John', search_pattern: 'lawnmower', report_all: false}]"
    )


async def guard_parse_discover(state: PlannerState) -> dict:
    """Combined node: runs intent guard, parse intent, and agent discovery
    all in parallel. Each LLM has its own focused prompt for reliability."""
    if state.get("iteration", 1) > 1:
        # On replan iterations, only re-discover (intent already parsed)
        messages_log = state.get("messages", [])
        discovery = AgentDiscovery()
        online = await discovery.get_online_agents()
        if not online:
            messages_log.append(AIMessage(content="Discovery: no agents online"))
            return {"online_agents": [], "error": "No agents are online", "messages": messages_log}
        for agent in online:
            card, caps = await asyncio.gather(
                discovery.get_agent_card(agent["host"], agent["port"]),
                discovery.get_capabilities(agent["host"], agent["port"]),
            )
            if card:
                agent["card"] = card
            if caps:
                agent["capabilities"] = caps
        messages_log.append(AIMessage(content=f"Discovery: {len(online)} agents online"))
        return {"online_agents": online, "messages": messages_log}

    prompt = state["prompt"]
    messages_log = state.get("messages", [])

    async def _llm_guard():
        try:
            guard_llm = create_llm().with_structured_output(IntentGuard, strict=True)
            return await guard_llm.ainvoke([
                SystemMessage(content=_GUARD_PROMPT),
                HumanMessage(content=f"User prompt: {prompt}"),
            ])
        except Exception as e:
            logger.warning(f"Intent guard LLM failed, allowing: {e}")
            return None

    async def _discover():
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
        return online or []

    # Guard and discover run concurrently; parse waits for discover
    # so it can use actual capabilities in the prompt
    guard_result, online_agents = await asyncio.gather(
        _llm_guard(), _discover()
    )

    # Build parse prompt with capabilities from discovered agents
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

    # 1. Check guard result — if rejected, discard parse result
    if guard_result and not guard_result.is_valid_task:
        logger.info(f"Intent guard rejected: {guard_result.reason}")
        messages_log.append(AIMessage(content=f"Intent guard: rejected - {guard_result.reason}"))
        return {
            "error": f"NOT_VALID_TASK: {guard_result.reason}",
            "messages": messages_log,
        }
    if guard_result:
        messages_log.append(AIMessage(content=f"Intent guard: passed - {guard_result.reason}"))

    # 2. Process parse result
    if parse_result is None:
        intent = _fallback_intent(prompt)
        step_descs = [f"{s['task_type']}:{s.get('action','') or s.get('target_type','')}" for s in intent['steps']]
        messages_log.append(AIMessage(content=f"Parse (fallback): {len(intent['steps'])} steps [{', '.join(step_descs)}]"))
    else:
        intent = parse_result.model_dump()
        step_descs = [f"{s['task_type']}:{s.get('action','') or s.get('target_type','')}" for s in intent['steps']]
        messages_log.append(AIMessage(content=f"Parse: {len(intent['steps'])} steps [{', '.join(step_descs)}], multi={intent['multi_agent']}"))
        logger.info(f"Parsed intent: {intent}")

    # 3. Process discovery
    if not online_agents:
        messages_log.append(AIMessage(content="Discovery: no agents online"))
        return {"intent": intent, "online_agents": [], "error": "No agents are online", "messages": messages_log}

    logger.info(f"Discovered {len(online_agents)} online agents: {[a['id'] for a in online_agents]}")
    messages_log.append(AIMessage(content=f"Discovery: {len(online_agents)} agents online"))

    return {"intent": intent, "online_agents": online_agents, "messages": messages_log}




def _fallback_intent(prompt: str) -> dict:
    """Fallback keyword-based intent classification, supports composite tasks."""
    p = prompt.lower()
    steps = []

    action_map = {
        "forward": ["forward", "go ahead", "move forward", "advance"],
        "backward": ["backward", "go back", "move back", "reverse", "retreat"],
        "turn_left": ["turn left", "left turn", "rotate left"],
        "turn_right": ["turn right", "right turn", "rotate right"],
        "stand_up": ["stand up", "get up", "rise"],
        "sit_down": ["sit down", "crouch", "lower"],
        "stop": ["stop", "halt", "freeze"],
        "push_up": ["push up", "pushup", "push-up"],
        "wave": ["wave", "say hi", "say hello", "greet"],
        "look_left": ["look left"],
        "look_right": ["look right"],
        "look_up": ["look up"],
        "look_down": ["look down"],
        "dance": ["dance", "dancing"],
    }

    # Split by commas and "then" to find multiple actions
    parts = [s.strip() for s in p.replace(" then ", ",").split(",") if s.strip()]

    for part in parts:
        matched = False

        # Check direct control actions
        for action, keywords in action_map.items():
            if any(kw in part for kw in keywords):
                steps.append({
                    "task_type": "direct_control",
                    "target_type": "none",
                    "search_pattern": "none",
                    "action": action,
                    "description": part,
                })
                matched = True
                break

        if matched:
            continue

        # Agent mode — determine target and search pattern
        if any(kw in part for kw in ["face", "person", "people", "human"]):
            target = "face"
        elif any(kw in part for kw in ["red", "blue", "green", "color", "colour"]):
            target = "color"
        elif any(kw in part for kw in ["qr", "barcode", "code"]):
            target = "qr_code"
        else:
            target = "object"

        if any(kw in part for kw in ["detect", "look", "observe"]):
            pattern = "stationary"
        elif any(kw in part for kw in ["search", "patrol", "find"]):
            if "spiral" in part:
                pattern = "spiral"
            elif "expanding" in part or "square" in part:
                pattern = "expanding_square"
            else:
                pattern = "lawnmower"
        else:
            pattern = "lawnmower"

        is_report = any(kw in part for kw in ["report", "observe", "what do you see", "look around"])
        steps.append({
            "task_type": "agent",
            "target_type": target,
            "search_pattern": pattern,
            "action": "none",
            "description": part,
            "report_all": is_report,
        })

    if not steps:
        steps.append({
            "task_type": "agent",
            "target_type": "object",
            "search_pattern": "lawnmower",
            "action": "none",
            "description": prompt,
        })

    return {
        "steps": steps,
        "urgency": "medium",
        "multi_agent": len(steps) == 1,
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
            "search_pattern": "lawnmower",
            "action": "none",
            "description": prompt,
        }]

    # Determine execution mode based on step types
    step_types = {s.get("task_type") for s in steps}

    # Agent Mode: Central watches stream, Pi's LLM decides actions
    if "agent" in step_types:
        return await _execute_agent(selected[0], steps, prompt, messages_log)

    # Execute Mode: pure direct_control → send to Pi directly, no LLM
    client = A2AClient()
    metadata = {"steps": steps, "total_steps": len(steps)}

    step_descs = [s.get("description", s.get("task_type", "?")) for s in steps]
    messages_log.append(AIMessage(content=f"Execute: sending {len(steps)} steps [{', '.join(step_descs)}]"))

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
    search_pattern controls whether Pi moves (lawnmower/spiral/...) or stays still (stationary)."""
    import uuid
    from .detection_engine import SearchMission, run_search_mission

    agent_step = next((s for s in steps if s.get("task_type") == "agent"), steps[0])
    target_type = agent_step.get("target_type", "any")
    target_name = agent_step.get("target_name", "")
    search_pattern = agent_step.get("search_pattern", "stationary")
    valid_patterns = {"stationary", "lawnmower", "spiral", "expanding_square"}
    if search_pattern not in valid_patterns:
        search_pattern = "stationary"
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
    """
    Reflection node: evaluate results and decide whether to replan.
    Following AgenticNetwork's Auction Supervisor pattern.
    """
    results = state.get("agent_results", [])
    iteration = state.get("iteration", 1)
    messages_log = state.get("messages", [])

    if not results or all(r.get("status") == "error" for r in results):
        messages_log.append(AIMessage(content="Reflection: no valid results, recommend replan"))
        return {
            "verification_status": "FAIL",
            "verification_recommendation": "replan",
            "messages": messages_log,
        }

    # Build result summary for LLM
    success_results = [r for r in results if r.get("status") == "success"]
    result_lines = []
    for r in success_results:
        result_lines.append(f"- {r.get('agent_id', '?')}: {r.get('response', '')[:200]}")
    results_summary = "\n".join(result_lines)

    try:
        reflection_llm = create_llm().with_structured_output(ShouldContinue, strict=True)

        # Check if task contains direct_control steps
        intent = state.get("intent", {})
        has_direct_control = any(
            s.get("task_type") == "direct_control" for s in intent.get("steps", [])
        )

        sys_msg = SystemMessage(content=f"""You are a reflection judge for a PiCrawler robot patrol system.

Evaluate the patrol/search results and decide whether to STOP or CONTINUE.

{"IMPORTANT: This task contains direct control actions (movement/posture commands). If the agent reports 'completed' or 'success', STOP immediately. Do NOT replan direct control tasks — repeating them would cause the robot to perform the same physical actions again." if has_direct_control else ""}

Decision rules:
- STOP (should_continue=false): Results look reasonable - mission completed, status is 'completed', or direct control actions executed
- CONTINUE (should_continue=true): Results have actual errors (connection failed, timeout, agent crashed) and retrying may help
- Do NOT replan just because 0 detections were found — that may be a genuine negative (nothing to detect)

Quality issues (quality_issue=true):
- If all agents report 0 detections but were asked to find something specific, this is a genuine negative. Set should_continue=false, quality_issue=true.
- If results seem garbled or incomplete, set should_continue=true to retry.""")

        user_msg = HumanMessage(content=f"""Task: {state['prompt']}
Iteration: {iteration}/{MAX_REPLANS}

Results:
{results_summary}""")

        response = await reflection_llm.ainvoke([sys_msg, user_msg])

        if response.quality_issue:
            status = "PASS"
            recommendation = "success"
            messages_log.append(AIMessage(content=f"Reflection: quality issue noted but accepting - {response.reason}"))
        elif response.should_continue and iteration < MAX_REPLANS:
            status = "FAIL"
            recommendation = "replan"
            messages_log.append(AIMessage(content=f"Reflection: replan - {response.reason}"))
        else:
            status = "PASS"
            recommendation = "success"
            messages_log.append(AIMessage(content=f"Reflection: accept - {response.reason}"))

        logger.info(f"Reflection: continue={response.should_continue}, quality_issue={response.quality_issue}, reason={response.reason}")

    except Exception as e:
        logger.warning(f"LLM reflection failed: {e}, using fallback")
        status, recommendation = _fallback_reflection(results)
        messages_log.append(AIMessage(content=f"Reflection (fallback): {status}"))

    return {
        "verification_status": status,
        "verification_recommendation": recommendation,
        "messages": messages_log,
    }


def _fallback_reflection(results: list[dict]) -> tuple[str, str]:
    """Fallback rule-based reflection when LLM fails."""
    success = [r for r in results if r.get("status") == "success"]
    if success:
        return "PASS", "success"
    return "FAIL", "replan"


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

    # Check if this is an agent task → skip LLM summary (Pi decided actions)
    steps = intent.get("steps", [])
    step_types = {s.get("task_type") for s in steps}
    is_detection_task = bool("agent" in step_types)

    if is_detection_task:
        # Lightweight summary — no LLM call (Pi handled decision-making)
        summary = (
            f"Mission completed: {len(success_results)} agent(s), "
            f"{len(error_results)} failed.\n\n{combined}"
        )
        logger.info("Summarize: lightweight mode (detection task, Pi decided)")
    else:
        try:
            llm = create_llm()
            messages = [
                SystemMessage(content=(
                    "You are summarizing patrol results from multiple PiCrawler robots. "
                    "Merge the detection results, deduplicate findings, and produce a concise "
                    "mission report. Include: total agents used, total detections, key findings, "
                    "and area coverage."
                )),
                HumanMessage(content=f"Results from {len(success_results)} agent(s):\n\n{combined}"),
            ]
            response = await llm.ainvoke(messages)
            summary = response.content
        except Exception as e:
            logger.warning(f"LLM summary failed: {e}, using raw results")
            summary = (
                f"{len(success_results)} agent(s) completed, "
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


def after_execute(state: PlannerState) -> Literal["reflect", "skip_reflect"]:
    """After execution, skip reflection for agent mode
    (Central already did detection + Pi decided actions, no need to verify)."""
    intent = state.get("intent", {})
    steps = intent.get("steps", [])
    step_types = {s.get("task_type") for s in steps}
    if "agent" in step_types:
        logger.info("Skipping reflection (agent mode)")
        return "skip_reflect"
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
    Optimized LangGraph workflow:

    START -> guard_parse_discover -> [rejected: handle_error -> END]
                                  -> [continue: route -> execute -> [search/detect: summarize -> END]
                                                                  -> [direct_control: reflection -> check_status]
                                                                       [success: summarize -> END]
                                                                       [replan: guard_parse_discover -> ...]
                                                                       [max_replans: summarize -> END]
                                                                       [error: handle_error -> END]

    Optimizations vs original:
    1. guard + parse merged into one LLM call (saves ~2s)
    2. discovery runs in parallel with LLM (saves ~3s)
    3. search/detect tasks skip reflection + LLM summarize (saves ~5s)
    """
    graph = StateGraph(PlannerState)

    # Nodes
    graph.add_node("guard_parse_discover", guard_parse_discover)
    graph.add_node("route_task", route_task)
    graph.add_node("execute_task", execute_task)
    graph.add_node("reflection", reflection)
    graph.add_node("check_status", check_status)
    graph.add_node("summarize", summarize)
    graph.add_node("handle_error", handle_error)

    # Edges
    graph.add_edge(START, "guard_parse_discover")

    graph.add_conditional_edges("guard_parse_discover", after_intent_guard, {
        "continue": "route_task",
        "rejected": "handle_error",
    })

    graph.add_edge("route_task", "execute_task")

    # After execute: search/detect tasks skip reflection (Pi decides actions)
    graph.add_conditional_edges("execute_task", after_execute, {
        "reflect": "reflection",
        "skip_reflect": "summarize",
    })

    graph.add_edge("reflection", "check_status")

    graph.add_conditional_edges("check_status", after_check_status, {
        "success": "summarize",
        "replan": "guard_parse_discover",   # loop back (only re-discovers on iteration > 1)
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
