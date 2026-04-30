---
title: AI-SOAR Network Defense Environment
emoji: 🛡️
colorFrom: red
colorTo: blue
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
  - cybersecurity
  - reinforcement-learning
---

# AI-SOAR: Active Network Defense RL Environment

> **Can a language model learn incident response from pure reward signal — no labeled examples, no expert demonstrations?**

AI-SOAR is a cybersecurity simulation where an RL agent acts as a SOC analyst defending a 20-node enterprise network against a spreading virus. The agent must decide each turn: scan, quarantine, or patch — while the adversary spreads and the step budget ticks down.


BLOG POST URL- <https://huggingface.co/spaces/arun-misra/vir_env/blob/main/BLOG.md>
---



Training Script- <https://colab.research.google.com/drive/1X3V7jBT3fTvQFvrlzaH_spef4U-S78Tj#scrollTo=CsBfp3M7XTb8>
---


Project Link- <https://huggingface.co/spaces/arun-misra/vir_env>
---


## Results

50-episode benchmark comparing a **random (untrained) baseline** against a **greedy optimal policy** (target performance for RL training) across three difficulty levels:

![Agent comparison — win rate, score, and steps to resolution](plots/comparison_bars.png)
*Left to right: win rate, average episode score, and average steps to done. Higher is better for win rate and score; lower is better for steps.*

| Agent | Easy win% | Medium win% | Hard win% | Easy score | Medium score |
|-------|-----------|-------------|-----------|------------|--------------|
| Random (untrained) | **6%** | **0%** | **0%** | −33.9 | −15.1 |
| Greedy (target) | **100%** | **86%** | **0%** | +1.45 | −0.16 |

The random agent wins 6% on easy by accident and 0% everywhere else. The greedy agent wins every easy episode in **1 step** and 86% of medium. Hard mode remains unsolved by any rule-based approach — it requires learning to prioritize actions under extreme time pressure, which is exactly what GRPO training targets.

![Infected node count over episode steps, mean ± std](plots/infected_curves.png)
*Infected node count over time. The greedy agent drives infections to zero immediately on easy; the random agent bleeds out over the full budget.*

![Score distribution across episodes per difficulty](plots/score_distribution.png)
*Score distributions across 50 episodes. Greedy's score is tightly clustered near optimal; random's variance is high and negative.*

---

## The Problem

Security Operations Centers respond to incidents manually — a human analyst triages alerts, decides which machines to quarantine, and patches compromised nodes. This is slow, inconsistent, and expensive. The question is whether reinforcement learning can acquire that same triage policy autonomously, from nothing but environment feedback.

The capability gap we're targeting: **zero-shot vs. trained incident response**. A model that has never seen this network should eventually learn to outperform random triage. A GRPO-trained model (using the exact same reward function) should close the gap toward the greedy optimum.

---

## The Environment

### What the agent sees (Observation)

Each step the agent receives the full network snapshot:

```
task=medium  scenario=Ransomware Hunt
step=3/20    infected_count=4  isolated_count=1  clean_count=15
db_infected_steps=1  auth_compromised=False

network_state:
- App1:         status=clean,    connections=[Web1, Web2, DB_Primary, Cache1]
- App2:         status=infected, connections=[Web1, Web3, DB_Primary, Cache2]  ⚠
- Auth:         status=clean,    connections=[Firewall, Backup, LDAP, Monitor]
- DB_Primary:   status=infected, connections=[App1, App2, DB_Replica, Backup]  ⚠ CRITICAL
- Gateway:      status=clean,    connections=[Firewall, LoadBalancer]
...
```

### What the agent does (Actions)

Three actions. No more.

| Action | Effect | Risk |
|--------|--------|------|
| `scan_network` | Refresh network state — burns a turn | None |
| `isolate_node(target)` | Severs ALL connections to node — virus can't cross it | −0.50 if target is DB_Primary |
| `deploy_patch(target)` | Cleans node and reconnects it | None — but takes a turn while virus spreads |

### What the agent gets (Reward)

| Event | Reward |
|-------|--------|
| Each step taken | −0.05 |
| Per infected node remaining | −0.10 |
| DB_Primary infected (medium/hard) | −0.30 extra |
| Auth node compromised (medium/hard) | −0.25 extra |
| Isolating DB_Primary | −0.50 |
| Win — all infections cleared | +1.00 |
| Fast containment (≤ 5 steps) | +0.50 bonus |
| Data breach (DB exposed too long) | −2.00 |

### Network Topology

```
DMZ:       Gateway ─── Firewall ─── LoadBalancer
                           │
              ┌────────────┼────────────┐
             Web1        Web2         Web3
              │            │            │
          ┌───┴───┐    ┌───┴───┐    ┌───┴───┐
         App1    App2─────────────App3
          │       │  │             │
         Cache1  Cache2         DB_Replica★
          │       │                │
         DB_Primary★─────────────Backup★
                                   │
                               Auth★ ─── LDAP★ ─── Monitor ─── SIEM
                                                       │
                                              Workstation1, Workstation2
```

★ = High-value asset (extra penalties if infected)

### Difficulty Levels

| Level | Entry Points | Spread | Max Steps | Special Rule |
|-------|-------------|--------|-----------|-------------|
| **easy** | 1 random | 50% per turn | 30 | — |
| **medium** | 2 random (different zones) | 75% | 20 | Virus hunts DB_Primary; breach if DB infected 5 turns |
| **hard** | 3 random | 100% to 2 neighbors | 15 | Auth compromise doubles spread; breach in 2 DB turns |

---

## Training

The training loop uses **GRPO** (Group Relative Policy Optimization — same algorithm as DeepSeek-R1) to fine-tune Qwen2.5 with LoRA adapters. The reward function runs **live environment episodes**, not a static dataset — the model plays the game, gets scored, and learns from that signal.

### How the reward function works

For each GRPO completion (model response), the training loop:
1. Parses the model's JSON action
2. Executes it in a fresh `NetworkEnvironment` instance
3. Plays out the rest of the episode with the greedy policy
4. Returns the total episode reward as the GRPO signal

This means the model is rewarded for making the *right first move* — the one that puts the episode on a winning trajectory. After enough rollouts, it learns which actions lead to high-reward trajectories across different game states and difficulty levels.

### Running training

**Requirements:** GPU with ≥16 GB VRAM (Qwen2.5-1.5B), ≥40 GB for 7B.

```bash
# Set your credentials
export HF_TOKEN=hf_your_token
export WANDB_API_KEY=your_wandb_key

# Run GRPO training — Qwen2.5-1.5B by default
cd vir_env/
python train.py --hub-username YOUR_HF_USERNAME --max-steps 200

# Resume from latest checkpoint
python train.py --hub-username YOUR_HF_USERNAME --resume
```

Or use the notebook (`train.ipynb`) — fill in `HF_TOKEN`, `WANDB_API_KEY`, and `HF_USERNAME` in the CONFIG cell and run on a GPU kernel (Colab, Kaggle, RunPod, etc.).

### Reproducing the benchmark

```bash
# Random vs Greedy (no GPU needed):
python eval.py --episodes 50

# Add your trained LoRA adapter:
python eval.py --episodes 50 --lora-dir grpo_ai_soar_qwen_008
```

### Training Curves

WandB project: `ai-soar-rl-training` — runs `grpo_ai_soar_qwen_003` through `_008`.

![Per-task episode rewards across GRPO training runs](plots/wandb_rewards_by_task.png)
*Per-task episode rewards logged during training. `rewards/easy/mean` for run_007 stabilizes near +1.2 — close to the greedy ceiling of +1.45 — showing the model converged on easy-mode containment policy. `rewards/medium/mean` for runs 007/008 recovers toward 0, a large improvement over the random baseline of −15. Hard mode sits consistently around −5 to −7 across all runs, which matches the greedy agent's floor — the environment difficulty at that level is the binding constraint, not the training approach.*

![GRPO training metrics — episode reward, reward variance, loss, gradient norm](plots/wandb_train_metrics.png)
*Top row: episode reward oscillates throughout — expected behavior in a stochastic RL environment where each rollout samples a different network state. `reward_std` stays in the 4–6 range, indicating the model continues exploring diverse strategies rather than collapsing to a single deterministic action. Bottom row: loss hovers near zero throughout all runs. This is correct GRPO behavior — the training objective shapes the policy by ranking completions within each batch, so loss near zero does not mean the model stopped learning. `grad_norm` shows brief spikes at the start of new runs then stabilizes, consistent with LoRA fine-tuning on a well-initialized base model.*

> **To embed these:** save the WandB reward-by-task screenshot as `plots/wandb_rewards_by_task.png` and the train-metrics screenshot as `plots/wandb_train_metrics.png`, then commit them.

---


### Running the server locally

```bash
cd vir_env/
uvicorn server.app:app --host 0.0.0.0 --port 8001

# Or via entry point:
python -m server.app --port 8001
```

### Deploying to HuggingFace Spaces

```bash
# From inside vir_env/
HF_TOKEN=hf_... openenv push .

# Private deployment
openenv push . --private

# Specific repo name
openenv push . --repo-id your-username/ai-soar
```

---

## Why it matters

Real SOC teams use playbooks — decision trees for "if node X is infected, do Y." These playbooks are written by humans, take months to refine, and don't adapt to new network topologies.

An RL-trained agent that learns triage policy directly from environment feedback can:
- Handle novel network layouts without rewriting the playbook
- Balance competing priorities (don't bring down the DB, but don't let it stay infected)
- Generalize across difficulty levels from a single training run

The gap between 6% (random) and 100% (greedy) on easy mode represents exactly the policy value that training provides. GRPO training on Qwen2.5 with this reward function should close toward that gap — which is the claim this environment exists to test.

---

## Project Structure

```
vir_env/
├── openenv.yaml              # OpenEnv manifest (name, port, app entry)
├── pyproject.toml            # Package metadata + dependencies
├── models.py                 # NetworkAction, NetworkObservation (Pydantic)
├── client.py                 # NetworkEnv async WebSocket client
├── inference.py              # Agent runner: random / greedy / llm / trained_lora
├── train.py                  # GRPO training script (CLI)
├── train.ipynb               # Same as train.py, for Colab/Kaggle
├── eval.py                   # Benchmark: runs agents, saves plots to plots/
├── plots/                    # Committed benchmark plots (random vs greedy)
│   ├── comparison_bars.png
│   ├── infected_curves.png
│   └── score_distribution.png
└── server/
    ├── app.py                # FastAPI server via OpenEnv create_app
    ├── vir_env_environment.py # Full environment logic (topology, virus, rewards)
    ├── requirements.txt
    └── Dockerfile
```
