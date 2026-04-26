"""
RL training script for Active Network Defense (AI-SOAR).

This script trains a small local policy with GRPO using:
- Unsloth FastLanguageModel
- TRL GRPOTrainer
- Custom reward from NetworkEnvironment.step(...)
- Weights & Biases live logging

Run from the vir_env directory, for example:
    python train.py --max-steps 120 --num-rows 64
"""

from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import inspect
import json
import random
import re
import sys
import textwrap
import types
import os
from typing import Any, Dict, List

import wandb
from datasets import Dataset

from models import NetworkAction
from server.vir_env_environment import NetworkEnvironment, NETWORK_TOPOLOGY


MODEL_NAME = "unsloth/Qwen2.5-1.5B-Instruct-bnb-4bit"
MAX_SEQ_LENGTH = 1024
VALID_ACTIONS = ("scan_network", "isolate_node", "deploy_patch")
ALL_NODES = list(NETWORK_TOPOLOGY.keys())


TRAIN_SYSTEM_PROMPT = textwrap.dedent(
    """
    You are an AI SOC analyst defending a 20-node enterprise network against active malware spread.

    Zones: DMZ (Gateway, Firewall, LoadBalancer) → Web (Web1-3) → App (App1-3)
           → Data (DB_Primary★, DB_Replica★, Backup★, Cache1-2)
           → Auth/Mgmt (Auth★, LDAP★, Monitor, SIEM) → Internal (Workstation1-2)
    ★ = critical asset.

    You must return only JSON with keys:
    {
      "action_type": "scan_network|isolate_node|deploy_patch",
      "target": "NodeName or null",
      "reasoning": "one short sentence"
    }

    Policy:
    1. ONLY act on INFECTED nodes — check node status carefully.
    2. DB_Primary infected → deploy_patch immediately (isolating it costs -0.50 penalty).
    3. Auth infected → isolate_node immediately (it doubles all spread rates).
    4. Any other infected node → isolate_node to stop spread.
    5. All infections cleared → deploy_patch on isolated nodes to restore network.
    6. AT RISK nodes are still CLEAN — never isolate them.
    """
).strip()


def observation_to_prompt_text(obs: Any) -> str:
    """Render one observation snapshot into a stable prompt string."""
    lines = [
        f"task={obs.task}",
        f"scenario={getattr(obs, 'scenario_name', obs.task)}",
        f"step={obs.step}/{obs.max_steps}",
        f"infected_count={obs.infected_count}",
        f"isolated_count={obs.isolated_count}",
        f"clean_count={obs.clean_count}",
        f"db_infected_steps={getattr(obs, 'db_infected_steps', 0)}",
        f"auth_compromised={getattr(obs, 'auth_compromised', False)}",
        f"last_message={obs.message}",
        "",
        "network_state:",
    ]

    for node, info in sorted(obs.network_state.items()):
        status = info.get("status", "unknown")
        conns = ", ".join(info.get("connections", [])) or "none"
        lines.append(f"- {node}: status={status}, connections=[{conns}]")

    return "\n".join(lines)


def build_training_dataset(num_rows: int = 64) -> Dataset:
    """
    Build a diverse dataset by sampling observations from different tasks and
    game states (not just the reset state). This exposes the model to mid-game
    situations it will actually face during an episode.
    """
    env = NetworkEnvironment()
    tasks = ["easy", "medium", "hard"]
    prompts = []

    for i in range(num_rows):
        task = tasks[i % len(tasks)]
        env.reset(task=task)

        # Advance env by 0–4 random valid actions to get diverse states
        n_advance = random.randint(0, 4)
        for _ in range(n_advance):
            obs = env._get_observation()
            if obs.done:
                break
            infected = [n for n, info in obs.network_state.items()
                        if info.get("status") == "infected"]
            if infected:
                action = NetworkAction(
                    action_type="isolate_node",
                    target=random.choice(infected),
                    reasoning="advance state",
                )
            else:
                action = NetworkAction(action_type="scan_network", reasoning="advance state")
            env.step(action)

        obs = env._get_observation()
        obs_text = observation_to_prompt_text(obs)
        prompts.append(
            f"{TRAIN_SYSTEM_PROMPT}\n\nCurrent observation:\n{obs_text}\n\nReturn only one JSON action."
        )

    return Dataset.from_dict({"prompt": prompts})


def completion_to_text(completion: Any) -> str:
    """Normalize GRPO completion payloads across TRL versions into plain text."""
    if isinstance(completion, str):
        return completion

    if isinstance(completion, dict):
        content = completion.get("content", completion)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict):
                    if isinstance(item.get("text"), str):
                        parts.append(item["text"])
                    elif isinstance(item.get("content"), str):
                        parts.append(item["content"])
                elif isinstance(item, str):
                    parts.append(item)
            return "\n".join(parts)
        return str(content)

    if isinstance(completion, list):
        parts: List[str] = []
        for item in completion:
            parts.append(completion_to_text(item))
        return "\n".join(p for p in parts if p)

    return str(completion)


def parse_action_from_text(text: str) -> NetworkAction:
    """Extract JSON from model output and map it to NetworkAction."""
    raw = (text or "").strip()

    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = re.sub(r"^json", "", raw, flags=re.IGNORECASE).strip()

    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return NetworkAction(
            action_type="scan_network",
            target=None,
            reasoning="No JSON found in completion; fallback action.",
        )

    try:
        payload: Dict[str, Any] = json.loads(match.group(0))
    except Exception:
        return NetworkAction(
            action_type="scan_network",
            target=None,
            reasoning="JSON parse failure; fallback action.",
        )

    raw_action = payload.get("action_type", "scan_network")
    action_type = "scan_network"

    if isinstance(raw_action, str):
        action_candidate = raw_action.strip().lower()
        if action_candidate in VALID_ACTIONS:
            action_type = action_candidate
        else:
            # Handle outputs like "isolate_node|deploy_patch" or noisy text.
            tokens = re.split(r"[^a-z_]+", action_candidate)
            for token in tokens:
                if token in VALID_ACTIONS:
                    action_type = token
                    break

    target = payload.get("target")
    if isinstance(target, str):
        target = target.strip() or None
    elif target is not None:
        target = str(target)

    try:
        return NetworkAction(
            action_type=action_type,
            target=target,
            reasoning=str(payload.get("reasoning", "")),
        )
    except Exception:
        return NetworkAction(
            action_type="scan_network",
            target=None,
            reasoning="Validation fallback to safe action.",
        )


def _greedy_action(obs: Any) -> NetworkAction:
    """Greedy fallback policy used to complete an episode after the model's first move."""
    infected = [n for n, info in obs.network_state.items()
                if isinstance(info, dict) and info.get("status") == "infected"]
    if "DB_Primary" in infected:
        return NetworkAction(action_type="deploy_patch", target="DB_Primary", reasoning="patch DB_Primary")
    if "Auth" in infected:
        return NetworkAction(action_type="isolate_node", target="Auth", reasoning="isolate Auth")
    non_db = [n for n in infected if n not in {"DB_Primary", "DB_Replica"}]
    if non_db:
        return NetworkAction(action_type="isolate_node", target=non_db[0], reasoning="isolate infected")
    if "DB_Replica" in infected:
        return NetworkAction(action_type="isolate_node", target="DB_Replica", reasoning="isolate DB_Replica")
    # Patch any isolated node to restore the network
    isolated = [n for n, info in obs.network_state.items()
                if isinstance(info, dict) and info.get("status") == "isolated"]
    if isolated:
        return NetworkAction(action_type="deploy_patch", target=isolated[0], reasoning="restore isolated node")
    return NetworkAction(action_type="scan_network", reasoning="scan")


def environment_reward_func(prompts: List[Any], completions: List[Any], **kwargs: Any) -> List[float]:
    """
    Full-episode reward function.

    For each completion:
      1. The model's parsed action is the FIRST move of the episode.
      2. A greedy policy completes the remaining steps.
      3. The total accumulated reward across the full episode is returned.

    This teaches the model that its first action has consequences beyond
    the immediate step — a good opener leads to faster wins.
    """
    rewards: List[float] = []

    for completion in completions:
        env = NetworkEnvironment()
        task = random.choice(["easy", "medium", "hard"])
        env.reset(task=task)

        # Model's first action
        text = completion_to_text(completion)
        action = parse_action_from_text(text)
        obs = env.step(action)
        total_reward = float(obs.reward or 0.0)

        # Greedy rollout for the rest of the episode
        max_remaining = env.max_steps - 1
        for _ in range(max_remaining):
            if obs.done:
                break
            action = _greedy_action(obs)
            obs = env.step(action)
            total_reward += float(obs.reward or 0.0)

        rewards.append(total_reward)

    return rewards


def load_model_and_tokenizer() -> Any:
    """Load 4-bit Qwen with Unsloth and attach LoRA adapters for 8GB VRAM."""
    try:
        from unsloth import FastLanguageModel, is_bfloat16_supported
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Failed to import Unsloth. Ensure CUDA-enabled PyTorch and a supported GPU setup."
        ) from exc

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        dtype=None,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )
    return model, tokenizer, is_bfloat16_supported()


def ensure_cuda_available() -> None:
    """Fail early with an actionable message when GPU Torch is not active."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available in this Python environment. "
            "Install a CUDA-enabled PyTorch build and re-run training. "
            "Current torch build appears to be CPU-only."
        )


def install_optional_trl_shims() -> None:
    """
    TRL may eagerly import optional judge integrations.

    Some environments have llm_blender/transformers incompatibilities that break
    GRPO import before training starts. We provide a minimal shim because this
    script does not use pairwise judges.
    """
    # Force a minimal shim to avoid known incompatibilities between
    # llm_blender and some transformers versions used in local setups.
    stub = types.ModuleType("llm_blender")
    stub.__spec__ = importlib.machinery.ModuleSpec("llm_blender", loader=None)

    class Blender:  # pragma: no cover
        def __init__(self, *args: Any, **kwargs: Any):
            raise RuntimeError(
                "llm_blender judge backend is unavailable in this environment."
            )

    stub.Blender = Blender
    sys.modules["llm_blender"] = stub


def import_trl_components() -> Any:
    """Import GRPO classes lazily after optional shims are installed."""
    install_optional_trl_shims()
    from trl import GRPOConfig, GRPOTrainer

    return GRPOConfig, GRPOTrainer


def build_trainer(
    model: Any,
    tokenizer: Any,
    dataset: Dataset,
    cfg: Any,
    grpo_trainer_cls: Any,
) -> Any:
    """Handle minor TRL API differences across versions."""
    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": cfg,
        "train_dataset": dataset,
        "reward_funcs": environment_reward_func,
    }

    init_params = inspect.signature(grpo_trainer_cls.__init__).parameters
    if "processing_class" in init_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in init_params:
        trainer_kwargs["tokenizer"] = tokenizer

    return grpo_trainer_cls(**trainer_kwargs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AI-SOAR policy with GRPO.")
    parser.add_argument("--num-rows", type=int, default=64, help="Prompt rows to generate (50-100 recommended).")
    parser.add_argument("--max-steps", type=int, default=120, help="Total GRPO optimization steps.")
    parser.add_argument("--output-dir", type=str, default="grpo_ai_soar_qwen", help="Checkpoint output directory.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_cuda_available()

    wandb.init(
        project="ai-soar-rl-training",
        name=f"grpo-{args.output_dir}",
        config={
            "model": MODEL_NAME,
            "max_steps": args.max_steps,
            "num_rows": args.num_rows,
            "output_dir": args.output_dir,
        },
    )

    model, tokenizer, bf16_supported = load_model_and_tokenizer()

    # TRL 0.24 expects this field on some model classes.
    if not hasattr(model, "warnings_issued"):
        setattr(model, "warnings_issued", {})

    GRPOConfig, GRPOTrainer = import_trl_components()
    train_dataset = build_training_dataset(num_rows=args.num_rows)

    training_config = GRPOConfig(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=5e-6,
        max_prompt_length=768,
        max_completion_length=128,
        num_generations=4,
        fp16=not bf16_supported,
        bf16=bf16_supported,
        save_steps=25,
        logging_steps=1,
        report_to="wandb",
    )

    trainer = build_trainer(
        model=model,
        tokenizer=tokenizer,
        dataset=train_dataset,
        cfg=training_config,
        grpo_trainer_cls=GRPOTrainer,
    )
    trainer.train()

    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    wandb.finish()

    model.push_to_hub("arun-misra/vir-env-lora-v2", token=os.getenv("HF_TOKEN"))
    tokenizer.push_to_hub("arun-misra/vir-env-lora-v2", token=os.getenv("HF_TOKEN"))
    print("LoRA pushed to Hub.")

if __name__ == "__main__":
    main()
