"""
AI-SOAR GRPO Training — HuggingFace Space
==========================================
Gradio UI that launches GRPO training in a background thread
and streams logs live. Checkpoints are saved every 25 steps
and the final adapter is pushed to your HF hub.

Required Space Secrets: HF_TOKEN, WANDB_API_KEY
"""

import glob
import importlib.machinery
import inspect
import json
import logging
import os
import queue
import random
import re
import sys
import textwrap
import threading
import time
import types
from typing import Any, Dict, List

import gradio as gr
import torch
import wandb
from datasets import Dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from transformers.integrations import WandbCallback

from models import NetworkAction
from server.vir_env_environment import NetworkEnvironment, NETWORK_TOPOLOGY

import huggingface_hub as _hfh
if not hasattr(_hfh, "HfFolder"):
    class _HfFolder:
        @staticmethod
        def get_token(): return os.environ.get("HF_TOKEN")
        @classmethod
        def save_token(cls, token): pass
        @classmethod
        def delete_token(cls): pass
    _hfh.HfFolder = _HfFolder
# ── globals ────────────────────────────────────────────────────────────────────
_log_queue: queue.Queue = queue.Queue()
_stop_event: threading.Event = threading.Event()
_training_thread: threading.Thread | None = None
_pending_task_rewards: Dict[str, float] = {}

MODEL_NAME  = "Qwen/Qwen2.5-7B-Instruct"
LORA_R      = 32
LORA_ALPHA  = 64
VALID_ACTIONS = ("scan_network", "isolate_node", "deploy_patch")
ALL_NODES   = list(NETWORK_TOPOLOGY.keys())

TRAIN_SYSTEM_PROMPT = textwrap.dedent("""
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
    1. ONLY act on INFECTED nodes.
    2. DB_Primary infected → deploy_patch immediately (-0.50 penalty to isolate).
    3. Auth infected → isolate_node immediately (doubles all spread rates).
    4. Any other infected node → isolate_node.
    5. All clear → deploy_patch on isolated nodes.
    6. AT RISK nodes are still CLEAN — never isolate them.
""").strip()


# ── helpers ────────────────────────────────────────────────────────────────────

def _log(msg: str):
    _log_queue.put(f"{msg}\n")


def observation_to_prompt_text(obs) -> str:
    lines = [
        f"task={obs.task}",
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
        conns  = ", ".join(info.get("connections", [])) or "none"
        lines.append(f"- {node}: status={status}, connections=[{conns}]")
    return "\n".join(lines)


def build_training_dataset(num_rows: int = 64) -> Dataset:
    env   = NetworkEnvironment()
    tasks = ["easy", "medium", "hard"]
    prompts = []
    for i in range(num_rows):
        task = tasks[i % len(tasks)]
        env.reset(task=task)
        for _ in range(random.randint(0, 4)):
            obs = env._get_observation()
            if obs.done:
                break
            infected = [n for n, info in obs.network_state.items() if info.get("status") == "infected"]
            action = NetworkAction(
                action_type="isolate_node" if infected else "scan_network",
                target=random.choice(infected) if infected else None,
                reasoning="advance state",
            )
            env.step(action)
        obs = env._get_observation()
        prompts.append([
            {"role": "system", "content": TRAIN_SYSTEM_PROMPT},
            {"role": "user",   "content": f"Current observation:\n{observation_to_prompt_text(obs)}\n\nReturn only one JSON action."},
        ])
    return Dataset.from_dict({"prompt": prompts})


def completion_to_text(completion) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        content = completion.get("content", completion)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict):
                    parts.append(item.get("text") or item.get("content") or "")
                elif isinstance(item, str):
                    parts.append(item)
            return "\n".join(parts)
        return str(content)
    if isinstance(completion, list):
        return "\n".join(completion_to_text(c) for c in completion if c)
    return str(completion)


def parse_action_from_text(text: str) -> NetworkAction:
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```json", "", raw, flags=re.IGNORECASE).strip("`").strip()
    m = re.search(r"\{.*\}", raw, re.DOTALL)
    if not m:
        return NetworkAction(action_type="scan_network", reasoning="No JSON")
    try:
        p = json.loads(m.group(0))
    except Exception:
        return NetworkAction(action_type="scan_network", reasoning="Parse error")
    raw_action = p.get("action_type", "scan_network")
    action_type = "scan_network"
    if isinstance(raw_action, str) and raw_action.strip().lower() in VALID_ACTIONS:
        action_type = raw_action.strip().lower()
    target = p.get("target")
    if isinstance(target, str):
        target = target.strip() or None
    return NetworkAction(action_type=action_type, target=target, reasoning=str(p.get("reasoning", "")))


def _greedy_action(obs) -> NetworkAction:
    infected = [n for n, info in obs.network_state.items()
                if isinstance(info, dict) and info.get("status") == "infected"]
    if "DB_Primary" in infected:
        return NetworkAction(action_type="deploy_patch", target="DB_Primary", reasoning="patch DB_Primary")
    if "Auth" in infected:
        return NetworkAction(action_type="isolate_node", target="Auth", reasoning="isolate Auth")
    non_db = [n for n in infected if n not in {"DB_Primary", "DB_Replica"}]
    if non_db:
        return NetworkAction(action_type="isolate_node", target=non_db[0], reasoning="isolate")
    if "DB_Replica" in infected:
        return NetworkAction(action_type="isolate_node", target="DB_Replica", reasoning="isolate replica")
    isolated = [n for n, info in obs.network_state.items()
                if isinstance(info, dict) and info.get("status") == "isolated"]
    if isolated:
        return NetworkAction(action_type="deploy_patch", target=isolated[0], reasoning="restore")
    return NetworkAction(action_type="scan_network", reasoning="scan")


def _task_from_prompt(prompt) -> str:
    try:
        for msg in (prompt if isinstance(prompt, list) else []):
            if isinstance(msg, dict) and msg.get("role") == "user":
                m = re.search(r"task=(easy|medium|hard)", msg.get("content", ""))
                if m:
                    return m.group(1)
    except Exception:
        pass
    return random.choice(["easy", "medium", "hard"])


def environment_reward_func(prompts, completions, **kwargs):
    rewards = []
    task_rewards: Dict[str, List[float]] = {"easy": [], "medium": [], "hard": []}
    batch_tasks = []
    for i, (prompt, completion) in enumerate(zip(prompts, completions)):
        env  = NetworkEnvironment()
        task = _task_from_prompt(prompt)
        batch_tasks.append(task)
        env.reset(task=task)
        text = completion_to_text(completion)
        if i == 0:
            try:
                user_content = prompt[-1]["content"] if isinstance(prompt, list) else str(prompt)
            except Exception:
                user_content = str(prompt)
            _log("=" * 55)
            _log("👁️  WHAT THE AI SAW:")
            _log(user_content[-800:])
            _log("-" * 55)
            _log("🧠 WHAT THE AI DID:")
            _log(text)
            _log("=" * 55)
        action = parse_action_from_text(text)
        obs    = env.step(action)
        total  = float(obs.reward or 0.0)
        for _ in range(env.max_steps - 1):
            if obs.done:
                break
            obs    = env.step(_greedy_action(obs))
            total += float(obs.reward or 0.0)
        rewards.append(total)
        task_rewards[task].append(total)
        if i == 0:
            _log(f"🏆 REWARD: {total:+.2f}")
    _log("  " + "  ".join(f"{t}:{r:+.1f}" for t, r in zip(batch_tasks, rewards)))
    _pending_task_rewards.clear()
    for t, rs in task_rewards.items():
        if rs:
            _pending_task_rewards[f"rewards/{t}/mean"] = sum(rs) / len(rs)
    return rewards


# ── checkpoint helpers ─────────────────────────────────────────────────────────

def _next_run_dir(base: str) -> str:
    nums = [int(d[len(base)+1:]) for d in glob.glob(f"{base}_???") if d[len(base)+1:].isdigit()]
    return f"{base}_{(max(nums)+1 if nums else 1):03d}"


def _find_latest_checkpoint(base: str):
    best, best_step = None, -1
    for run_dir in sorted(glob.glob(f"{base}*")):
        if not os.path.isdir(run_dir):
            continue
        for ckpt in glob.glob(os.path.join(run_dir, "checkpoint-*")):
            suffix = os.path.basename(ckpt).split("-")[-1]
            if suffix.isdigit() and int(suffix) > best_step:
                best_step = int(suffix)
                best = (run_dir, ckpt)
    return best


# ── training thread ────────────────────────────────────────────────────────────

class CleanWandbCallback(TrainerCallback):
    KEEP = frozenset({"loss", "reward", "reward_std", "learning_rate",
                      "epoch", "grad_norm", "completions/clipped_ratio"})

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and wandb.run:
            filtered = {k: v for k, v in logs.items() if k in self.KEEP}
            filtered.update(_pending_task_rewards)
            if filtered:
                filtered["trainer_step"] = state.global_step
                wandb.log(filtered)
        return control


def _run_training(max_steps: int, num_rows: int, output_base: str,
                  hf_username: str, resume: bool):
    try:
        logging.getLogger("trl").setLevel(logging.WARNING)
        logging.getLogger("transformers").setLevel(logging.WARNING)

        # ── checkpoint / wandb ──
        resume_ckpt = None
        if resume:
            found = _find_latest_checkpoint(output_base)
            if found:
                output_dir, resume_ckpt = found
                _log(f"Resuming from: {resume_ckpt}")
            else:
                output_dir = _next_run_dir(output_base)
                _log(f"No checkpoint found — fresh start: {output_dir}")
        else:
            output_dir = _next_run_dir(output_base)
            _log(f"Output dir: {output_dir}")

        os.makedirs(output_dir, exist_ok=True)
        wandb_id_file = os.path.join(output_dir, "wandb_run_id.txt")

        if resume and os.path.exists(wandb_id_file):
            with open(wandb_id_file) as f:
                _wandb_id = f.read().strip()
            wandb.init(project="ai-soar-rl-training", name=output_dir,
                       id=_wandb_id, resume="must",
                       config={"model": MODEL_NAME, "max_steps": max_steps, "num_rows": num_rows})
        else:
            wandb.init(project="ai-soar-rl-training", name=output_dir,
                       config={"model": MODEL_NAME, "max_steps": max_steps, "num_rows": num_rows})
            with open(wandb_id_file, "w") as f:
                f.write(wandb.run.id)

        _log(f"📊 wandb: {wandb.run.url}")

        wandb.define_metric("trainer_step")
        for _m in ("loss", "reward", "reward_std", "learning_rate", "grad_norm",
                   "completions/clipped_ratio",
                   "rewards/easy/mean", "rewards/medium/mean", "rewards/hard/mean"):
            wandb.define_metric(_m, step_metric="trainer_step")

        # ── model ──
        _log("Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        _log("Loading base model (bfloat16)...")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_NAME, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
        model.config.use_cache = False

        lora_cfg = LoraConfig(
            r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=0.0, bias="none",
            task_type=TaskType.CAUSAL_LM,
            target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
        model.warnings_issued = {}
        _log(f"LoRA ready — trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

        # ── TRL shim ──
        stub = types.ModuleType("llm_blender")
        stub.__spec__ = importlib.machinery.ModuleSpec("llm_blender", loader=None)
        sys.modules["llm_blender"] = stub
        from trl import GRPOConfig, GRPOTrainer

        # ── dataset ──
        _log(f"Building dataset ({num_rows} rows)...")
        train_dataset = build_training_dataset(num_rows=num_rows)
        _log(f"Dataset ready: {len(train_dataset)} rows")

        # ── config ──
        cfg = GRPOConfig(
            output_dir=output_dir,
            max_steps=max_steps,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            num_generations=8,
            learning_rate=5e-6,
            lr_scheduler_type="cosine",
            warmup_steps=20,
            max_completion_length=256,
            temperature=0.7,
            mask_truncated_completions=True,
            log_completions=False,
            bf16=True,
            fp16=False,
            save_steps=25,
            logging_steps=10,
            report_to="wandb",
            push_to_hub=True,
            hub_model_id=f"{hf_username}/{output_dir}",
            hub_private_repo=True,
            hub_strategy="end",
        )

        init_params = inspect.signature(GRPOTrainer.__init__).parameters
        kwargs: Dict[str, Any] = {
            "model": model, "args": cfg,
            "train_dataset": train_dataset, "reward_funcs": environment_reward_func,
        }
        kwargs["processing_class" if "processing_class" in init_params else "tokenizer"] = tokenizer

        trainer = GRPOTrainer(**kwargs)
        try:
            trainer.remove_callback(WandbCallback)
            trainer.add_callback(CleanWandbCallback())
        except Exception:
            pass

        _log(f"\n🚀 Training started — {max_steps} steps\n")
        result = trainer.train(resume_from_checkpoint=resume_ckpt)

        _log(f"\n✅ Training done — loss: {result.training_loss:.4f}")
        trainer.save_model(output_dir)
        tokenizer.save_pretrained(output_dir)
        wandb.finish()
        _log(f"💾 Saved → {output_dir}/")
        _log(f"🤗 HF → https://huggingface.co/{hf_username}/{output_dir}")

    except Exception as exc:
        _log(f"\n❌ ERROR: {exc}")
        import traceback
        _log(traceback.format_exc())


# ── Gradio UI ──────────────────────────────────────────────────────────────────

def start_training(max_steps, num_rows, output_base, hf_username, resume):
    global _training_thread
    if _training_thread and _training_thread.is_alive():
        return "⚠️ Training already running."
    _stop_event.clear()
    while not _log_queue.empty():
        _log_queue.get_nowait()
    _training_thread = threading.Thread(
        target=_run_training,
        args=(int(max_steps), int(num_rows), output_base, hf_username, resume),
        daemon=True,
    )
    _training_thread.start()
    return "✅ Training started — logs appear below"


def stream_logs():
    buffer = ""
    while True:
        try:
            line = _log_queue.get(timeout=1.0)
            buffer += line
            yield buffer
        except queue.Empty:
            if _training_thread and not _training_thread.is_alive():
                buffer += "\n[Training finished]\n"
                yield buffer
                break
            yield buffer


with gr.Blocks(title="AI-SOAR GRPO Training") as demo:
    gr.Markdown("# 🧠 AI-SOAR GRPO Training\nTrain Qwen2.5-7B-Instruct with LoRA on the Network Defense environment.")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("## Config")
            max_steps   = gr.Slider(50, 1000, value=500, step=50, label="Max Steps")
            num_rows    = gr.Slider(16, 256, value=64,  step=16,  label="Dataset Rows")
            output_base = gr.Textbox(value="grpo_ai_soar_qwen", label="Output Dir Base")
            hf_username = gr.Textbox(value="arun-misra",         label="HF Username")
            resume      = gr.Checkbox(value=False, label="Resume from latest checkpoint")
            start_btn   = gr.Button("🚀 Start Training", variant="primary")
            status_box  = gr.Textbox(label="Status", interactive=False)

        with gr.Column(scale=2):
            gr.Markdown("## Live Logs")
            log_box = gr.Textbox(
                label="", lines=35, max_lines=35,
                interactive=False, autoscroll=True,
            )

    start_btn.click(
        fn=start_training,
        inputs=[max_steps, num_rows, output_base, hf_username, resume],
        outputs=status_box,
    )
    demo.load(fn=stream_logs, outputs=log_box, every=2)


if __name__ == "__main__":
    demo.queue().launch(server_name="0.0.0.0", server_port=7860)
