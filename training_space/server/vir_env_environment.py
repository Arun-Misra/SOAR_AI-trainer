# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Network Defense Environment Implementation (AI-SOAR).

A cybersecurity simulation where an RL agent acts as a SOC analyst defending
a 20-node enterprise network against a spreading virus.

The agent has three tools: scan_network, isolate_node, and deploy_patch.
After every agent action the adversary (virus) attempts to spread to new nodes.
The episode ends when all infected nodes are eliminated or the step budget runs out.

Zone layout:
  DMZ:      Gateway, Firewall, LoadBalancer
  Web:      Web1, Web2, Web3
  App:      App1, App2, App3
  Data:     DB_Primary ★, DB_Replica ★, Backup ★, Cache1, Cache2
  Auth/Mgmt:Auth ★, LDAP ★, Monitor, SIEM
  Internal: Workstation1, Workstation2
"""

import random
from typing import Any, Dict, List, Optional
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import NetworkAction, NetworkObservation
except (ImportError, ValueError, ModuleNotFoundError):
    from models import NetworkAction, NetworkObservation

NETWORK_TOPOLOGY: Dict[str, List[str]] = {
    # DMZ
    "Gateway":      ["Firewall", "LoadBalancer"],
    "Firewall":     ["Gateway", "Web1", "Web2", "Web3", "Auth"],
    "LoadBalancer": ["Gateway", "Web1", "Web2", "Web3"],
    # Web Tier
    "Web1":         ["Firewall", "LoadBalancer", "App1", "App2"],
    "Web2":         ["Firewall", "LoadBalancer", "App1", "App2"],
    "Web3":         ["Firewall", "LoadBalancer", "App2", "App3"],
    # App Tier
    "App1":         ["Web1", "Web2", "DB_Primary", "Cache1"],
    "App2":         ["Web1", "Web2", "Web3", "DB_Primary", "DB_Replica", "Cache1", "Cache2"],
    "App3":         ["Web3", "DB_Replica", "Cache2"],
    # Data Tier
    "DB_Primary":   ["App1", "App2", "DB_Replica", "Backup"],
    "DB_Replica":   ["App2", "App3", "DB_Primary", "Backup"],
    "Backup":       ["DB_Primary", "DB_Replica", "Auth"],
    "Cache1":       ["App1", "App2"],
    "Cache2":       ["App2", "App3"],
    # Auth / Mgmt
    "Auth":         ["Firewall", "Backup", "LDAP", "Monitor"],
    "LDAP":         ["Auth", "Workstation1", "Workstation2"],
    "Monitor":      ["Auth", "SIEM"],
    "SIEM":         ["Monitor", "Workstation1", "Workstation2"],
    # Internal
    "Workstation1": ["LDAP", "SIEM"],
    "Workstation2": ["LDAP", "SIEM"],
}
HIGH_VALUE      = {"DB_Primary", "DB_Replica", "Auth", "LDAP", "Backup"}
DB_NODE         = "DB_Primary"
AUTH_NODE       = "Auth"

# Realistic virus entry points grouped by zone.
# High-value assets (DB, Auth, LDAP, Backup) are never initial entry points —
# they are targets the virus must work its way toward.
ENTRY_POINT_ZONES: Dict[str, List[str]] = {
    "dmz":      ["Gateway", "Firewall", "LoadBalancer"],
    "web":      ["Web1", "Web2", "Web3"],
    "app":      ["App1", "App2", "App3"],
    "internal": ["Workstation1", "Workstation2"],
}


def _sample_entry_points(count: int) -> List[str]:
    """
    Pick `count` initial infected nodes from different zones so entry points
    are spread across the network rather than clustered in one area.
    """
    zones = list(ENTRY_POINT_ZONES.keys())
    random.shuffle(zones)
    selected: List[str] = []
    for zone in zones[:count]:
        selected.append(random.choice(ENTRY_POINT_ZONES[zone]))
    return selected


TASK_CONFIG: Dict[str, Dict[str, Any]] = {
    "easy": {
        "scenario":         "Isolated Outbreak",
        "description":      "Single random entry point. Virus spreads at 50%. Identify and contain it.",
        "max_steps":        30,
        "entry_count":      1,
        "spread_chance":    0.5,
        "spread_count":     1,
        "goal_directed":    False,
        "breach_threshold": None,
        "auth_amplify":     False,
    },
    "medium": {
        "scenario":         "Ransomware Hunt",
        "description":      "Two random entry points from different zones. Virus hunts DB_Primary. Breach in 5 steps.",
        "max_steps":        20,
        "entry_count":      2,
        "spread_chance":    0.75,
        "spread_count":     1,
        "goal_directed":    True,
        "breach_threshold": 5,
        "auth_amplify":     False,
    },
    "hard": {
        "scenario":         "APT Intrusion",
        "description":      "Three random entry points. Auth compromise doubles spread. DB_Primary breach in 2 steps.",
        "max_steps":        15,
        "entry_count":      3,
        "spread_chance":    1.0,
        "spread_count":     2,
        "goal_directed":    True,
        "breach_threshold": 2,
        "auth_amplify":     True,
    },
}

STEP_PENALTY        = -0.05
INFECTED_PENALTY    = -0.10
DB_PENALTY          = -0.30
AUTH_PENALTY        = -0.25
DB_ISOLATE_PENALTY  = -0.50
FAST_WIN_BONUS      =  0.50
WIN_REWARD          =  1.00
DATA_BREACH_PENALTY = -2.00


class NetworkEnvironment(Environment):
    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        self._state                 = State(episode_id=str(uuid4()), step_count=0)
        self.spread_history:        List[Dict]           = []
        self.original_connections:  Dict[str, List[str]] = {}
        self.node_status:           Dict[str, str]       = {}
        self.connections:           Dict[str, List[str]] = {}
        self.max_steps:             int   = 20
        self.spread_chance:         float = 0.5
        self.spread_count:          int   = 1
        self.current_task:          str   = "easy"
        self.episode_rewards:       List[float] = []
        self.cumulative_score:      float = 0.0
        self.db_infected_steps:     int   = 0
        self.auth_compromised:      bool  = False
        self.goal_directed:         bool  = False
        self.breach_threshold:      Optional[int] = None
        self.auth_amplify:          bool  = False
        self.last_reward_breakdown: Dict[str, float] = {}

    def _infected_nodes(self) -> List[str]:
        return [n for n, s in self.node_status.items() if s == "infected"]

    def _get_observation(self, done=False, reward=0.0, message="") -> NetworkObservation:
        infected = [n for n, s in self.node_status.items() if s == "infected"]
        clean    = [n for n, s in self.node_status.items() if s == "clean"]
        isolated = [n for n, s in self.node_status.items() if s == "isolated"]
        config   = TASK_CONFIG.get(self.current_task, TASK_CONFIG["easy"])

        return NetworkObservation(
            network_state={
                node: {"status": self.node_status[node], "connections": list(self.connections[node])}
                for node in self.node_status
            },
            step=self._state.step_count,
            max_steps=self.max_steps,
            spread_events=self.spread_history[-5:],
            infected_count=len(infected),
            clean_count=len(clean),
            isolated_count=len(isolated),
            task=self.current_task,
            scenario_name=config["scenario"],
            message=message,
            done=done,
            reward=reward,
            cumulative_score=round(self.cumulative_score, 2),
            reward_breakdown=dict(self.last_reward_breakdown),
            db_infected_steps=self.db_infected_steps,
            auth_compromised=self.auth_compromised,
            metadata={
                "step_count":     self._state.step_count,
                "task":           self.current_task,
                "infected_nodes": infected,
                "clean_nodes":    clean,
                "isolated_nodes": isolated,
            },
        )

    def _spread_virus(self) -> List[str]:
        newly_infected   = []
        auth_is_infected = AUTH_NODE in self._infected_nodes()

        for node in list(self._infected_nodes()):
            clean_neighbours = [
                n for n in self.connections[node]
                if self.node_status.get(n) == "clean"
            ]
            if self.goal_directed:
                hv    = [n for n in clean_neighbours if n in HIGH_VALUE]
                other = [n for n in clean_neighbours if n not in HIGH_VALUE]
                candidates = (hv + other)[:self.spread_count]
            else:
                shuffled = list(clean_neighbours)
                random.shuffle(shuffled)
                candidates = shuffled[:self.spread_count]

            for target in candidates:
                chance = self.spread_chance
                if self.auth_amplify and auth_is_infected:
                    chance = min(1.0, chance * 2.0)
                if random.random() < chance:
                    self.node_status[target] = "infected"
                    newly_infected.append(target)
                    self.spread_history.append({
                        "from": node, "to": target,
                        "step": self._state.step_count,
                        "critical": target in HIGH_VALUE,
                    })
        return newly_infected

    def reset(self, task: str = "easy", **kwargs) -> NetworkObservation:
        config = TASK_CONFIG.get(task, TASK_CONFIG["easy"])
        self._state             = State(episode_id=str(uuid4()), step_count=0)
        self.current_task       = task
        self.max_steps          = config["max_steps"]
        self.spread_chance      = config["spread_chance"]
        self.spread_count       = config["spread_count"]
        self.goal_directed      = config["goal_directed"]
        self.breach_threshold   = config["breach_threshold"]
        self.auth_amplify       = config["auth_amplify"]
        self.episode_rewards    = []
        self.cumulative_score   = 0.0
        self.db_infected_steps  = 0
        self.auth_compromised   = False
        self.last_reward_breakdown = {}
        self.spread_history     = []
        self.connections        = {n: list(v) for n, v in NETWORK_TOPOLOGY.items()}
        self.original_connections = {n: list(v) for n, v in self.connections.items()}
        self.node_status        = {n: "clean" for n in NETWORK_TOPOLOGY}
        initial_infected        = _sample_entry_points(config["entry_count"])
        for node in initial_infected:
            self.node_status[node] = "infected"

        return self._get_observation(
            message=(f"[{task.upper()}] {config['scenario']} - {config['description']} "
                     f"Threats on: {', '.join(initial_infected)}. Budget: {self.max_steps} steps.")
        )

    def step(self, action: NetworkAction) -> NetworkObservation:
        self._state.step_count += 1
        reward    = STEP_PENALTY
        breakdown = {"step": STEP_PENALTY}
        message   = ""

        action_type = action.action_type.value
        target      = action.target

        if action_type == "scan_network":
            message = "[SCAN] Network topology refreshed."

        elif action_type == "isolate_node":
            if not target or target not in self.node_status:
                message = f"[ERROR] '{target}' is not a valid node."
            elif self.node_status[target] == "isolated":
                message = f"[WARN] {target} is already isolated."
            else:
                if target == DB_NODE:
                    reward += DB_ISOLATE_PENALTY
                    breakdown["db_isolate"] = DB_ISOLATE_PENALTY
                    message += "[CRITICAL] DB isolated - heavy downtime penalty applied. "
                for neighbour in list(self.connections[target]):
                    if target in self.connections[neighbour]:
                        self.connections[neighbour].remove(target)
                self.connections[target] = []
                self.node_status[target] = "isolated"
                message += f"[QUARANTINE] {target} - all interfaces severed."

        elif action_type == "deploy_patch":
            if not target or target not in self.node_status:
                message = f"[ERROR] '{target}' is not a valid node."
            elif self.node_status[target] == "clean" and self.node_status.get(target) != "isolated":
                message = f"[WARN] Patch wasted - {target} already clean."
            else:
                restored = []
                for neighbour in self.original_connections.get(target, []):
                    if self.node_status.get(neighbour) != "isolated":
                        if target not in self.connections[neighbour]:
                            self.connections[neighbour].append(target)
                        if neighbour not in self.connections[target]:
                            self.connections[target].append(neighbour)
                        restored.append(neighbour)
                self.node_status[target] = "clean"
                message = (f"[REMEDIATION] {target} cleaned and back online. "
                           f"Reconnected: {', '.join(restored) or 'none'}.")

        newly_infected = self._spread_virus()
        for n in newly_infected:
            crit = " - CRITICAL ASSET" if n in HIGH_VALUE else ""
            message += f" | [LATERAL MOVEMENT] {n} infected{crit}."

        infected_nodes = self._infected_nodes()

        # Standard infected penalty
        if infected_nodes:
            p = INFECTED_PENALTY * len(infected_nodes)
            reward += p
            breakdown["infected_nodes"] = p

        # DB/Auth extra penalties (medium + hard only)
        if self.current_task != "easy":
            if DB_NODE in infected_nodes:
                self.db_infected_steps += 1
                reward += DB_PENALTY
                breakdown["db_at_risk"] = DB_PENALTY
            else:
                self.db_infected_steps = 0

            if AUTH_NODE in infected_nodes:
                self.auth_compromised = True
                reward += AUTH_PENALTY
                breakdown["auth_compromised"] = AUTH_PENALTY
        else:
            if DB_NODE not in infected_nodes:
                self.db_infected_steps = 0

        # Termination
        done = False
        if self.breach_threshold and self.db_infected_steps >= self.breach_threshold:
            reward += DATA_BREACH_PENALTY
            breakdown["data_breach"] = DATA_BREACH_PENALTY
            done    = True
            message += (f" | DATA BREACH - DB exposed {self.db_infected_steps} steps. "
                        f"Exfiltration complete. Mission failed.")
        elif not infected_nodes:
            if self._state.step_count <= 5:
                reward += FAST_WIN_BONUS
                breakdown["fast_containment"] = FAST_WIN_BONUS
            reward += WIN_REWARD
            breakdown["win"] = WIN_REWARD
            done    = True
            message += " | All threats eliminated - network secured!"
        elif self._state.step_count >= self.max_steps:
            done    = True
            message += " | Step budget exhausted - mission failed."

        self.cumulative_score += reward
        self.last_reward_breakdown = breakdown
        self.episode_rewards.append(reward)
        return self._get_observation(done=done, reward=reward, message=message)

    @property
    def state(self) -> State:
        return self._state
