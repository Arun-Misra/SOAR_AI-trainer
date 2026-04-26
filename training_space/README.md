---
title: AI-SOAR GRPO Training
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 4.44.0
python_version: "3.10"
app_file: app.py
pinned: false
hardware: a10g-small
secrets:
  - HF_TOKEN
  - WANDB_API_KEY
---

# AI-SOAR GRPO Training Space

Trains Qwen2.5-7B-Instruct with LoRA using GRPO reinforcement learning on the Network Defense environment.

## Setup

1. Set **Secrets** in Space settings:
   - `HF_TOKEN` — HuggingFace token with write access
   - `WANDB_API_KEY` — your wandb API key

2. Hardware: **A10G small** (24 GB VRAM) minimum

## Files needed in this Space repo

```
app.py
requirements.txt
models.py               ← copy from vir_env/
server/                 ← copy from vir_env/server/
  __init__.py
  vir_env_environment.py
  app.py
```
