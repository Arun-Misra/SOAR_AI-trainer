"""
Inference Script — AI-SOAR Network Defense (vir_env)
=====================================================

Demonstrates the value of Reinforcement Learning by running two agents
side-by-side across all three difficulty levels:

    AGENT_MODE = "untrained"  →  picks random valid actions each step.
    AGENT_MODE = "trained"    →  follows a hardcoded greedy optimal policy.
    AGENT_MODE = "llm"        →  delegates every decision to an LLM via the
                                  OpenAI-compatible API (mirrors resume_env style).

MANDATORY ENVIRONMENT VARIABLES (for llm mode):
    API_BASE_URL   The API endpoint for the LLM (default: HuggingFace router)
    MODEL_NAME     The model identifier to use for inference
    HF_TOKEN       Your HuggingFace / API key
    IMAGE_NAME     Docker image name for the environment (from_docker_image)

STDOUT FORMAT (strictly followed for automated evaluation):

    [START] task=<task_name> env=<benchmark> model=<model_name>
    [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<score> rewards=<r1,r2,...,rn>

Rules:
    - One [START] per episode.
    - One [STEP] per step, immediately after env.step() returns.
    - One [END] after env.close(), always emitted (even on exception).
    - reward and rewards are formatted to 2 decimal places.
    - done and success are lowercase booleans: true or false.
    - error is the raw error string, or null if none.
    - All fields on one line, no newlines within a line.
    - Each task returns score in [0, 1].

Example:
    [START] task=easy env=vir_env model=trained-agent
    [STEP] step=1 action=isolate_node(Gateway) reward=0.85 done=true error=null
    [END] success=true steps=1 score=0.85 rewards=0.85
"""

import asyncio
import json
import os
import random
import re
import textwrap
from typing import List, Optional

try:
    import wandb
    _WANDB_AVAILABLE = callable(getattr(wandb, "init", None))
except ImportError:
    _WANDB_AVAILABLE = False

# Load .env file automatically when running locally.
# In Docker / HF Space the vars come from the container environment instead.
try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), ".env"), override=False)
except ImportError:
    pass  # python-dotenv not installed — rely on shell environment vars

from openai import OpenAI

# Direct imports — inference.py lives inside vir_env/, so we import siblings directly.
# (When run as a standalone script, Python's cwd is vir_env/ itself)
try:
    from vir_env import NetworkAction, NetworkEnv   # from parent dir (e.g. during docker eval)
except ModuleNotFoundError:
    from models import NetworkAction                 # local sibling (running: python inference.py)
    from client import NetworkEnv


# ---------------------------------------------------------------------------
# MANDATORY CONFIGURATION
# ---------------------------------------------------------------------------
IMAGE_NAME   = os.getenv("IMAGE_NAME", "vir_env")
API_KEY      = os.getenv("API_KEY") or os.getenv("HF_TOKEN") or "ollama"
API_BASE_URL = os.getenv("API_BASE_URL") or "http://127.0.0.1:11434/v1"
MODEL_NAME   = os.getenv("MODEL_NAME")   or "phi4-mini"
BENCHMARK    = "vir_env"

# "untrained" | "trained" | "llm"
AGENT_MODE   = os.getenv("AGENT_MODE", "llm")

# ---------------------------------------------------------------------------
# EPISODE SETTINGS
# ---------------------------------------------------------------------------
MAX_STEPS   = 30   # upper bound across all tasks (easy=30, medium=20, hard=15)
TEMPERATURE = 0.3
MAX_TOKENS  = 800

# Normalization constant for score — generous so a fast win scores well
MAX_TOTAL_REWARD = 2.0

# Score threshold to consider an episode successful
SUCCESS_SCORE_THRESHOLD = 0.3

# Tasks to run
TASKS = ["easy", "medium", "hard"]

# Known node names (used by random agent) — 20-node enterprise topology
ALL_NODES = [
    "Gateway", "Firewall", "LoadBalancer",
    "Web1", "Web2", "Web3",
    "App1", "App2", "App3",
    "DB_Primary", "DB_Replica", "Backup", "Cache1", "Cache2",
    "Auth", "LDAP", "Monitor", "SIEM",
    "Workstation1", "Workstation2",
]


# ---------------------------------------------------------------------------
# SYSTEM PROMPT  (used by llm mode)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = textwrap.dedent("""
    You are an AI SOC analyst in a race against a spreading virus.

    === NETWORK NODES (20-NODE ENTERPRISE) ===
    DMZ:       Gateway, Firewall, LoadBalancer
    Web Tier:  Web1, Web2, Web3
    App Tier:  App1, App2, App3
    Data Tier: DB_Primary (CRITICAL ★), DB_Replica (CRITICAL ★), Backup ★, Cache1, Cache2
    Auth/Mgmt: Auth (CRITICAL ★), LDAP ★, Monitor, SIEM
    Internal:  Workstation1, Workstation2

    === YOUR TOOLS ===
    1. scan_network         — Get full current network state.
    2. isolate_node(target) — Immediately cut ALL connections to target.
                              The virus cannot spread to/from isolated nodes.
                              WARNING: Isolating DB_Primary costs -0.50 extra penalty.
    3. deploy_patch(target) — Clean the node AND reconnect it to the network.

    === PRIORITY ===
    1. Look at INFECTED NODES — those are your ONLY targets.
    2. DB_Primary infected → deploy_patch IMMEDIATELY (never isolate it — heavy penalty).
    3. Auth infected → isolate_node IMMEDIATELY (doubles all spread rates).
    4. Any other infected node → isolate_node.
    5. All infections cleared → patch isolated nodes to restore network.

    ⚠ "AT RISK" nodes are still CLEAN — never isolate them.

    RESPOND ONLY with valid JSON — no markdown, no extra text:
    {
      "action_type": "scan_network | isolate_node | deploy_patch",
      "target": "NodeName or null",
      "reasoning": "One sentence."
    }
""").strip()



# ---------------------------------------------------------------------------
# STDOUT LOGGING  (exact format required by OpenEnv evaluation)
# ---------------------------------------------------------------------------

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val  = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# PROMPT BUILDER  (llm mode)
# ---------------------------------------------------------------------------

def build_user_prompt(obs) -> str:
    lines = ["=== NETWORK STATE ==="]
    for node, info in obs.network_state.items():
        status   = info.get("status", "unknown")
        conns    = info.get("connections", [])
        conn_str = ", ".join(conns) if conns else "ISOLATED"
        marker   = " ⚠" if status == "infected" else ""
        lines.append(f"  {node:10s} [{status:8s}]  links: {conn_str}{marker}")

    lines.append("")
    lines.append(f"Step {obs.step}/{obs.max_steps}  |  "
                 f"Infected: {obs.infected_count}  |  "
                 f"Clean: {obs.clean_count}  |  "
                 f"Isolated: {obs.isolated_count}")

    if obs.spread_events:
        lines.append("")
        lines.append("=== VIRUS SPREAD THIS EPISODE ===")
        for ev in obs.spread_events:
            lines.append(f"  Step {ev['step']}: {ev['from']} ──► {ev['to']}")

    lines.append("")
    lines.append(f"Last action result: {obs.message}")
    lines.append("")
    lines.append("What is your next move? Respond with JSON only.")
    return "\n".join(lines)



# ---------------------------------------------------------------------------
# LLM ACTION  (llm mode)
# ---------------------------------------------------------------------------

def get_llm_action(
    client: OpenAI,
    obs,
    history: List[str],
) -> NetworkAction:
    """Call the LLM and parse its output into a NetworkAction."""
    user_prompt = build_user_prompt(obs)

    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        raw = (completion.choices[0].message.content or "").strip()
        # Strip markdown fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1].lstrip("json").strip()
        json_match = re.search(r'\{.*\}', raw, re.DOTALL)
        if not json_match:
            raise ValueError("No JSON found in model response")
        parsed = json.loads(json_match.group())
        return NetworkAction(
            action_type=parsed.get("action_type", "scan_network"),
            target=parsed.get("target") or None,
            reasoning=parsed.get("reasoning", "No reasoning provided."),
        )
    except Exception as exc:
        print(f"[LLM ERROR] {type(exc).__name__}: {exc}", flush=True)
        return NetworkAction(
            action_type="scan_network",
            reasoning=f"Parse error — falling back to scan: {exc}",
        )


# ---------------------------------------------------------------------------
# TRAINED AGENT  (greedy optimal policy — simulates a trained RL agent)
# ---------------------------------------------------------------------------

def get_trained_action(obs) -> NetworkAction:
    """
    Greedy optimal policy: immediately eliminate infected nodes.

    Priority:
      1. Patch DB_Primary if infected (isolating it carries a -0.50 penalty).
      2. Isolate Auth if infected (stops spread amplification).
      3. Isolate all other infected nodes (fastest containment).
      4. Scan if unexpectedly clean.
    """
    infected = [
        node for node, info in obs.network_state.items()
        if isinstance(info, dict) and info.get("status") == "infected"
    ]
    if "DB_Primary" in infected:
        return NetworkAction(
            action_type="deploy_patch",
            target="DB_Primary",
            reasoning="Patching DB_Primary — isolation carries heavy penalty.",
        )
    if "Auth" in infected:
        return NetworkAction(
            action_type="isolate_node",
            target="Auth",
            reasoning="Isolating Auth — it doubles all spread rates while infected.",
        )
    non_db = [n for n in infected if n not in {"DB_Primary", "DB_Replica"}]
    if non_db:
        return NetworkAction(
            action_type="isolate_node",
            target=non_db[0],
            reasoning=f"Isolating {non_db[0]} to stop virus spread.",
        )
    if "DB_Replica" in infected:
        return NetworkAction(
            action_type="isolate_node",
            target="DB_Replica",
            reasoning="Isolating DB_Replica to protect data tier.",
        )
    return NetworkAction(
        action_type="scan_network",
        reasoning="Network appears clean. Verifying status.",
    )


# ---------------------------------------------------------------------------
# UNTRAINED AGENT  (random valid actions — baseline / control group)
# ---------------------------------------------------------------------------

def get_random_action(obs) -> NetworkAction:
    """
    Random agent: picks a uniformly random action type and target.
    Represents an agent with no learned policy.
    """
    action_type = random.choice(["scan_network", "isolate_node", "deploy_patch"])
    target      = random.choice(ALL_NODES) if action_type != "scan_network" else None
    return NetworkAction(
        action_type=action_type,
        target=target,
        reasoning="Random action — untrained baseline.",
    )


# ---------------------------------------------------------------------------
# TESTING SETTINGS
# ---------------------------------------------------------------------------
# Set to True to test against your locally running server (on port 8000).
# Set to False for the final Docker/OpenEnv submission validation.
USE_LOCAL_SERVER = True
LOCAL_SERVER_URL = "http://localhost:8001"


# ---------------------------------------------------------------------------
# EPISODE RUNNER
# ---------------------------------------------------------------------------

async def run_episode(client: Optional[OpenAI], task: str) -> None:
    """Run one full defense episode for a given task difficulty."""
    model_label = MODEL_NAME if AGENT_MODE == "llm" else f"{AGENT_MODE}-agent"
    log_start(task=task, env=BENCHMARK, model=model_label)

    history:      List[str]   = []
    rewards:      List[float] = []
    steps_taken:  int         = 0
    score:        float       = 0.0
    success:      bool        = False
    env           = None

    if _WANDB_AVAILABLE:
        from uuid import uuid4
        wandb.init(project="vir_env", name=f"{model_label}-{task}-{uuid4().hex[:6]}", reinit=True,
                   config={"agent_mode": AGENT_MODE, "task": task, "model": model_label})

    try:
        if USE_LOCAL_SERVER:
            env = NetworkEnv(base_url=LOCAL_SERVER_URL)
        else:
            env = await NetworkEnv.from_docker_image(IMAGE_NAME)

        result = await env.reset(task=task)
        obs    = result.observation

        for step in range(1, MAX_STEPS + 1):
            if result.done:
                break

            # Select action based on agent mode
            if AGENT_MODE == "llm":
                action = get_llm_action(client, obs, history)
            elif AGENT_MODE == "trained":
                action = get_trained_action(obs)
            else:
                action = get_random_action(obs)

            result = await env.step(action)
            obs    = result.observation

            reward = result.reward or 0.0
            done   = result.done
            error  = None

            rewards.append(reward)
            steps_taken = step

            action_label = action.action_type.value
            if action.target:
                action_label += f"({action.target})"

            history.append(
                f"Step {step}: action={action_label} reward={reward:+.2f} "
                f"infected={obs.infected_count}"
            )

            log_step(
                step=step,
                action=action_label,
                reward=reward,
                done=done,
                error=error,
            )

            if _WANDB_AVAILABLE and wandb.run is not None:
                wandb.log({
                    "step":             step,
                    "infected_count":   obs.infected_count,
                    "isolated_count":   obs.isolated_count,
                    "reward":           reward,
                    "action_type":      action.action_type.value,
                    "target":           action.target or "none",
                    "db_infected_steps":getattr(obs, "db_infected_steps", 0),
                    "done":             done,
                })

            if done:
                break

        total_reward = sum(rewards)
        score        = total_reward / MAX_TOTAL_REWARD
        score        = min(max(score, 0.01), 0.99)
        success      = score >= SUCCESS_SCORE_THRESHOLD

        if _WANDB_AVAILABLE and wandb.run is not None:
            wandb.log({
                "episode/won":         success,
                "episode/total_steps": steps_taken,
                "episode/total_reward":total_reward,
                "episode/score":       score,
            })

    except Exception as exc:
        log_step(
            step=steps_taken + 1,
            action="scan_network",
            reward=0.0,
            done=True,
            error=str(exc),
        )

    finally:
        if env is not None:
            try:
                await env.close()
            except Exception:
                pass
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def load_lora_agent():
    """Load LoRA-trained model. Returns a callable agent or None if unavailable."""
    lora_dir = os.getenv("LORA_DIR", "grpo_ai_soar_qwen")
    try:
        from unsloth import FastLanguageModel
        import torch, re as _re, json as _json
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=lora_dir, max_seq_length=1024, load_in_4bit=True, dtype=None)
        FastLanguageModel.for_inference(model)
        print(f"[INFO] LoRA model loaded from {lora_dir}")

        def _agent(obs) -> NetworkAction:
            prompt = (
                "<|im_start|>system\nYou are an AI SOC analyst. Return only JSON: "
                '{"action_type": "scan_network|isolate_node|deploy_patch", "target": "NodeName or null", "reasoning": "..."}'
                "<|im_end|>\n<|im_start|>user\n"
                + "\n".join(f"{n}: {i.get('status')} links=[{', '.join(i.get('connections',[]))}]"
                            for n, i in obs.network_state.items())
                + f"\nstep={obs.step}/{obs.max_steps} infected={obs.infected_count}"
                + "<|im_end|>\n<|im_start|>assistant\n"
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=128, temperature=0.3,
                                     do_sample=True, pad_token_id=tokenizer.eos_token_id)
            raw = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            m = _re.search(r"\{.*\}", raw, _re.DOTALL)
            if not m:
                return NetworkAction(action_type="scan_network", reasoning="parse error")
            try:
                p = _json.loads(m.group())
                return NetworkAction(action_type=p.get("action_type", "scan_network"),
                                     target=p.get("target") or None,
                                     reasoning=p.get("reasoning", ""))
            except Exception:
                return NetworkAction(action_type="scan_network", reasoning="json error")

        return _agent
    except Exception as e:
        print(f"[WARN] Could not load LoRA model: {e}")
        return None


async def main() -> None:
    print(f"[DEBUG] AGENT_MODE={AGENT_MODE!r}")
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY) if AGENT_MODE == "llm" else None

    if AGENT_MODE == "trained_lora":
        lora_fn = load_lora_agent()
        if lora_fn is None:
            print("[ERROR] trained_lora mode requires a valid LORA_DIR and GPU. Exiting.")
            return
        # Patch get_trained_action to use lora_fn
        global get_trained_action
        get_trained_action = lora_fn

    for task in TASKS:
        await run_episode(client, task)


if __name__ == "__main__":
    asyncio.run(main())
