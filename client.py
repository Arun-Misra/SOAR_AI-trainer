# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Network Defense (AI-SOAR) Environment Client."""

from typing import Dict

from openenv.core import EnvClient
from openenv.core.client_types import StepResult
from openenv.core.env_server.types import State

from .models import NetworkAction, NetworkObservation


class NetworkEnv(
    EnvClient[NetworkAction, NetworkObservation, State]
):
    """
    Client for the Network Defense (AI-SOAR) Environment.

    Maintains a persistent WebSocket connection to the environment server,
    enabling efficient multi-step interactions with low latency.
    Each client instance has its own dedicated environment session on the server.

    Example:
        >>> # Connect to a running server
        >>> with NetworkEnv(base_url="http://localhost:8000") as client:
        ...     result = client.reset(task="easy")
        ...     print(result.observation.infected_count)
        ...
        ...     action = NetworkAction(action_type="isolate_node", target="Gateway")
        ...     result = client.step(action)
        ...     print(result.observation.message)

    Example with Docker:
        >>> # Automatically start container and connect
        >>> client = NetworkEnv.from_docker_image("vir_env-env:latest")
        >>> try:
        ...     result = client.reset(task="hard")
        ...     action = NetworkAction(action_type="scan_network")
        ...     result = client.step(action)
        ... finally:
        ...     client.close()
    """

    def _step_payload(self, action: NetworkAction) -> Dict:
        """
        Convert NetworkAction to JSON payload for the step message.

        Args:
            action: NetworkAction instance with action_type, target, and reasoning.

        Returns:
            Dictionary representation suitable for JSON encoding.
        """
        return {
            "action_type": action.action_type.value,
            "target":      action.target,
            "reasoning":   action.reasoning,
        }

    def _parse_result(self, payload: Dict) -> StepResult[NetworkObservation]:
        """
        Parse server response into StepResult[NetworkObservation].

        Args:
            payload: JSON response data from the server.

        Returns:
            StepResult with a fully-populated NetworkObservation.
        """
        obs_data = payload.get("observation", {})
        observation = NetworkObservation(
            network_state=obs_data.get("network_state", {}),
            step=obs_data.get("step", 0),
            max_steps=obs_data.get("max_steps", 20),
            infected_count=obs_data.get("infected_count", 0),
            clean_count=obs_data.get("clean_count", 0),
            isolated_count=obs_data.get("isolated_count", 0),
            task=obs_data.get("task", "easy"),
            message=obs_data.get("message", ""),
            spread_events=obs_data.get("spread_events", []),
            scenario_name=obs_data.get("scenario_name", ""),
            cumulative_score=obs_data.get("cumulative_score", 0.0),
            reward_breakdown=obs_data.get("reward_breakdown", {}),
            db_infected_steps=obs_data.get("db_infected_steps", 0),
            auth_compromised=obs_data.get("auth_compromised", False),
            done=payload.get("done", False),
            reward=payload.get("reward"),
            metadata=obs_data.get("metadata", {}),
        )


        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=payload.get("done", False),
        )

    def _parse_state(self, payload: Dict) -> State:
        """
        Parse server response into a State object.

        Args:
            payload: JSON response from a state request.

        Returns:
            State object with episode_id and step_count.
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
