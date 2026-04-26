# I Taught an AI to Fight Viruses (Not the COVID Kind)


ok so the idea was basically cybersecurity people (SOC analysts) sit around watching dashboards and when something goes wrong they have to figure out what's infected, what to quarantine, what to clean. Cool job, very stressful, lots of coffee.

What if you let an AI do it?

That's it. That was the pitch. Before we knew what was happening I had pulled out my laptop and started talking to my companions(sad, its gemini and gpt with claude) and friends.

We called it AI-SOAR. Active Network Defense. The acronym kind of works if you don't think about it too hard.

## What we actually built

A simulation. 20 fake computers along with db, apis, apps, auth, all connected to each other in a way that looks like a small company's network. A virus starts somewhere on this network and tries to spread. The AI agent gets three buttons it can press, and it has to use those buttons to stop the virus before everything is on fire.

That's the whole thing. It sounds simple but oh boy.

Here's the network btw:

```
DMZ:       Gateway, Firewall, LoadBalancer
Web:       Web1, Web2, Web3
App:       App1, App2, App3
Data:      DB_Primary, DB_Replica, Backup, Cache1, Cache2
Auth/Mgmt: Auth, LDAP, Monitor, SIEM
Internal:  Workstation1, Workstation2
```

The "★" assets in the code are DB_Primary, DB_Replica, Backup, Auth, and LDAP. Those are the ones you really, really don't want to lose. If the database stays infected for too long the simulation just ends and tells you you've had a data breach. Game over. Try again.

I spent like an hour drawing the connection graph on paper because I wanted it to look like a realistic enterprise network. Gateway connects to the firewall. Firewall to the web servers. Web servers to the app layer. App layer to the data layer. You know, normal stuff. Then the auth zone hangs off the firewall on the side because that's how it usually goes.

The Workstation nodes are just there for flavor honestly. They never really matter to the gameplay but it felt weird to not have any user-facing endpoints. They're like, the Bob from Accounting machines.

## The virus

The virus isn't smart. It's an algorithm with one job: at the end of every turn, look at every infected node, then try to infect a clean neighbor.

Three difficulty levels.

**Easy** — one infected node to start, 50% chance to spread, gives you 30 steps. This is the tutorial. If you can't beat this you should probably go back and read the prompt again.

**Medium** — two infected nodes from different zones (so the virus is already in two places), 75% spread, the virus actively *prioritizes* high-value targets. Also you only have 20 steps. Also if the database stays infected 5 turns in a row, instant fail.

**Hard** — three entry points, 100% spread, infects TWO neighbors per turn, only 15 steps, AND if the auth node gets compromised then the spread rate doubles. The data breach threshold drops to 2 steps. This is mean. I know because I lost to it like 30 times during testing.

Hard mode is genuinely hard. I tuned it for a while and there's a window between "trivially winnable" and "literally impossible" that's pretty narrow when you've got 100% spread and aggressive targeting.

## The three buttons

The agent only gets three actions. We kept it tight on purpose because if you give the model 15 different tools it just panics and uses scan over and over.

```
scan_network          - look at the whole network
isolate_node(target)  - cut all connections to a node
deploy_patch(target)  - clean an infected node and reconnect it
```

scan_network is like F5 on your dashboard. Doesn't change anything, just shows you what's happening. Useful when you're not sure what state things are in but burns a turn.

isolate_node is the nuclear option. You sever every single link to that node. The virus literally cannot spread to it or from it anymore because there are no edges. But the node is also offline now, which is fine for some Web1 box but absolutely catastrophic for DB_Primary because then your app servers can't talk to the database. So we put a -0.50 penalty on isolating the DB. The model has to learn that.

deploy_patch is the gentle one. It cleans the node AND keeps it online. You'd think you'd just always patch right? Wrong. Patching takes a turn and meanwhile the virus is still spreading from OTHER infected nodes. So if there are 3 infected nodes, patching one of them while the other two are still infecting their neighbors is kind of a losing strategy. You usually want to isolate first to stop the bleed, then patch later to restore service.

This whole thing is basically the patch-vs-quarantine tradeoff that real incident responders deal with. We didn't plan that, it just sort of fell out of the mechanics. I felt very smart for a few minutes when I realized.

## Three agents

We made three different "brains" the agent can use. The point of the demo is showing the difference between them.

### the random one

```python
action_type = random.choice(["scan_network", "isolate_node", "deploy_patch"])
target = random.choice(ALL_NODES) if action_type != "scan_network" else None
```

That's the entire policy. No state, no logic, no nothing. It just rolls dice. You can imagine how this goes. It will isolate the DB on turn 1 just because it can. It will patch a clean Workstation while the auth server is melting. It scans 4 turns in a row sometimes. It's kind of mesmerizing to watch fail.

This is our control group. Every demo needs a "look how bad it is without training" baseline and this is ours.

We then used gemma3:4b and the results were... ded(was isolating auth while the virus was just entering through gateway)

### the "trained" one (lol)

ok confession. The "trained" mode in inference.py isn't actually a trained model. It's a hand-written policy that does what a perfectly trained agent would do. Four if-statements:

```
if DB_Primary infected:    deploy_patch DB_Primary
elif Auth infected:        isolate_node Auth  
elif anything else infected: isolate_node it
else:                      scan_network
```

That's it. That's the policy. And it WRECKS easy mode. It usually wins in 4-5 steps. Even on medium mode it does pretty well, like 40% win rate, which is way better than random's 1%.


The reason this is here is because at a hackathon you don't always have time to actually train a model AND show it working. The greedy policy basically "cheats" by knowing the optimal moves. But it shows the *delta* between random and good. That delta is what RL gets you, in theory.

### the LLM one

We hooked up a chat completions endpoint (OpenAI compatible, so you can point it at Ollama, HuggingFace, whatever). System prompt explains the rules, user prompt is the current observation, the model returns JSON.

The system prompt is basically begging the model to behave:

> "DB_Primary infected → deploy_patch IMMEDIATELY (never isolate it — heavy penalty)"

Caps lock and everything. And you know what? It still tries to isolate the database sometimes. I have spent so much time being mad at language models for ignoring system prompts. Sometimes it'll respond with markdown code fences even though I told it not to. Sometimes it returns "scan_network" 5 turns in a row while every node is infected. Sometimes it just like, vibes.

But sometimes it's actually really good. Like, makes the right call, isolates the auth server early, patches DB at the right moment. When it works, it works. When it doesn't, you laugh and move on.

## The actual RL part

Here's where I have to be honest. We *did* train a real model. We used GRPO (Group Relative Policy Optimization, the algorithm DeepSeek uses for their reasoning models) on top of Qwen2.5-7B-Instruct with LoRA and GRPO. The adapters are sitting in `grpo_ai_soar_qwen_008` if you want to look.

The way GRPO works is roughly: for each prompt, generate a *bunch* of different completions. Score each one with a reward function. Then train the model to be more likely to produce the high-scoring completions, scaled by how much better they were than the group average. No critic network, no value function, no PPO clipping (well, there's still some clipping, but you get the idea). Just relative scoring within a group.

The reward function is the simulator itself:

```
-0.05 every step           (don't dawdle)
-0.10 per infected node    (clean up your mess)
-0.50 if you isolate DB    (don't break the database)
-2.00 if DB stays infected (don't lose the database)
+1.00 if you win           (the carrot)
+0.50 fast-win bonus       (the bigger carrot)
```

The training loop generates rollouts (let the model play through episodes), scores them, then does the GRPO update. We used Unsloth for the fast trainer because we had like one weekend and Unsloth makes the GPU go brrr. There's a whole `unsloth_compiled_cache/` folder in the repo with the auto-generated trainer variants. I did not write any of those. Unsloth wrote them for me. Bless that library. But then!
I CAME TO KNOW ABOUT ...DRUMROLLSSSS... Credits given for HF(it was known before but server glitches)
I used a HF space to deploy an instant jupyter space with L40sGPU working under the hood. Felt like Blessedd by Charles Babbage

Did it actually learn anything? Here's what the WandB curves look like across 8 runs:

![per-task rewards](vir_env/plots/wandb_rewards_by_task.png)

The `rewards/easy/mean` line for run_007 is the one I keep staring at. It goes up to about 1.2–1.4 and just... stays there. The greedy ceiling is 1.45. So the model is basically playing optimal easy-mode after a couple hundred steps — not by being told the rules, but by playing the game enough times that it internalized them.

Medium mode improved a lot too. The random baseline sits at −15 on medium. The trained runs push that up toward 0. Not perfect but dramatically better.

Hard mode is flat for everyone at around −5 to −7. And that's actually fine — the greedy agent scores similarly on hard. At 100% spread to 2 neighbors with only 15 steps, you need to make perfect decisions every single turn. The model is limited by the environment's difficulty at that level, not by insufficient training. It's a real research problem, not a bug.

Then there's the loss curve, which looks like this:

![train metrics](vir_env/plots/wandb_train_metrics.png)

It's basically zero the whole time. When I first saw this I thought something was broken. But it's actually correct — GRPO doesn't minimize cross-entropy the way supervised learning does. It ranks completions within a batch and shifts the policy toward the higher-scoring ones. The loss can be near zero while the policy is actively changing. The thing to watch is the reward curve, not the loss.

The `reward_std` staying at 4–6 across all runs is also a good sign. High variance between completions means the model is still exploring different strategies. When that number collapses to zero, the model has gone fully deterministic — which usually means it got stuck on a bad local strategy and stopped trying anything else. We never saw that.

Also `grad_norm` spikes at the beginning of each new run and then settles. That's just the LoRA adapter adjusting to the reward signal at the start of training. After 50-100 steps it stabilizes. Consistent across all 8 runs.

We ran 8 runs total (003 through 008, plus two with a different naming convention). The patterns are consistent across all of them. That's actually meaningful — if the reward signal was noise, you'd see wildly different curves run to run. Instead they all tell the same story: easy converges, medium improves, hard is hard.

## The framework

Everything sits on top of OpenEnv, Meta's open-source framework for building RL environments. The split is: there's an environment server (FastAPI, runs on port 8001) and a client that talks to it over WebSocket. You can host the server locally, in Docker, or on a HuggingFace Space (we did all three at various points).

The agent code doesn't care where the server is. It just calls `env.reset(task="hard")` and `env.step(action)` and gets observations back. Means you can swap the brain (random, greedy, LLM, trained LoRA) without touching anything on the environment side. We did this so much during testing.

The whole project actually started from another OpenEnv project called `resume_env` (it's a resume scoring sim). We took the structure of that one — `models.py`, `server/`, the create_app gradio thing — and rebuilt it for the cybersecurity scenario. Standing on shoulders etc.

## Things that broke (a partial list)

**Hard mode was unwinnable.** First version of hard mode was 100% spread to 2 neighbors with random targeting. By turn 3 the entire network was infected. I thought I had a bug for like an hour before I realized no, the math just makes it impossible. Added the goal-directed targeting (virus prioritizes the data tier) and adjusted spread counts. Now it's beatable but still mean like very very raree.

**The model learned to do nothing.** Early training runs were a disaster. The model would just scan_network forever because the per-step penalty was small and the penalty for isolating wrong was big, so the safest bet was to just... not act. I had to rebalance the rewards a couple times. Now the infected_node penalty grows with each turn an infection persists, so paralysis costs more than action.

**isolating after no infections.** There's a corner case where if the agent isolates a healthy node, it just... loses connectivity for no reason. We didn't punish this enough early on. Added a check.

**Async hell.** OpenEnv's client is async. Our trainer thread is sync. wandb wants its own thread. Gradio has its own event loop. At one point I had like 4 layers of asyncio and threading and I genuinely could not tell you which thread was running which thing. There's a `_pending_task_rewards` dict that's basically a hack to pass data between the reward function and the wandb callback at the right step. Don't look at it too hard.

**LoRA loading.** First time we tried loading the trained adapter on inference, the GPU OOM'd. The base model is 7B params. We had to switch to bfloat16, set device_map="auto", and pray. It works now but I'm not 100% sure why.

**The HuggingFace Space deployment.** Took like 3 hours of fighting with secrets and Dockerfiles to get the inference Space talking to the env Space. There's a USE_HF_SPACE flag in inference.py that lets you point at a deployed environment. That's a battle scar.

## Did it work

I mean. Yes. Like, actually yes.

We ran 50 episodes each for the random agent and the greedy agent:

| | Easy | Medium | Hard |
|---|---|---|---|
| Random win% | 6% | 0% | 0% |
| Greedy win% | 100% | 86% | 0% |

Random wins 6% of easy episodes by accident. Greedy wins every single easy episode in one step — average 1.0 steps to done, which is the theoretical minimum. Medium at 86%. Hard at 0% for both, because hard is genuinely hard.

The trained LoRA runs (from WandB) show easy-mode rewards near the greedy ceiling after 200 steps. Medium improves from −15 to near 0 to slight positive. Hard is the open problem, and honestly hard being hard is part of the point — we designed it to require learned behavior that rule-based approaches can't handle cuz of lack of time.

The demo runs cleanly. The trained model loads and plays episodes. WandB logged 8 runs worth of reward curves. Weights are on the hub.

But also: the LLM mode still occasionally tries to isolate a clean node because it "looked suspicious." I have made peace with this.

Hackathon project. Do not deploy to production. We are not liable.

## What I actually learned

Reward functions are weirdly philosophical. You sit there going "ok what do I actually want this thing to do" and then you realize you need to encode that in numbers and the numbers don't capture all the nuance and the model finds the gap and exploits it. We had a bug for a while where the model figured out it could maximize score by just scanning forever on easy mode because the per-step cost was less than the cost of a wrong action. I had to rebalance.

Building the *environment* is harder than training the *agent*. Like, way harder. Once the env is right, the agent kind of trains itself (in theory, with caveats). But getting the env to behave realistically, have the right difficulty curve, the right reward shape, the right edge cases — that's where all the work is.

RL is slow and that's fine. You don't get the immediate gratification of supervised learning. You run training for hours and look at the reward curve and squint and go "is that going up? I think it's going up?" Then you wait some more. You learn patience. Or you learn to log everything to wandb so you can pretend you're doing other work while it trains.

LLMs as policies are funny. They sort of work, sort of don't, and when they fail they fail in really *human-shaped* ways — they ignore instructions, they overthink, they get confident, they doubt themselves. It's hard to be mad at the model when it does dumb stuff because, like, I do dumb stuff too.

## Try it

If you want to run it:

```
cd vir_env
python -m server.app --port 8001    # this is the env server
python inference.py                  # this is the agent
```

Set AGENT_MODE in `.env` to `untrained`, `trained`, `llm`, or `trained_lora`. The first three work out of the box. The last one needs a GPU and the LoRA adapter weights.

Training is in `train.py` (run it on a real GPU please, not your laptop, your laptop will cry). The HuggingFace Space variant is in `training_space/app.py` and gives you a Gradio UI for the same thing.

That's it. That's the project. We built a tiny cybersecurity simulator and taught a language model to play it by handing it rewards. It works. Sometimes spectacularly, sometimes embarrassingly. I would do it again.


(if you find a bug please don't tell me. or do, but be gentle.)
