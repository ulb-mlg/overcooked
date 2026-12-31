import sys
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence

import cv2
import numpy as np
import pygame
from marlenv.models import (
    ContinuousSpace,
    DiscreteMARLEnv,
    DiscreteSpace,
    Observation,
    State,
    Step,
)
from marlenv.utils import Schedule

from overcooked.mdp import Action, OvercookedEnv, OvercookedGridworld, OvercookedState


@dataclass
class Overcooked(DiscreteMARLEnv):
    horizon: int
    shaping_factor: Schedule

    def __init__(
        self,
        oenv: OvercookedEnv,
        shaping_factor: float | Schedule = 1.0,
        name_suffix: str | None = None,
        first_delivery: bool = False,
    ):
        if isinstance(shaping_factor, (int, float)):
            shaping_factor = Schedule.constant(shaping_factor)
        self.shaping_factor = shaping_factor
        self._oenv = oenv
        assert isinstance(oenv.mdp, OvercookedGridworld)
        self._mdp = oenv.mdp
        self._visualizer = None
        width, height, layers = tuple(self._mdp.lossless_state_encoding_shape)
        # -1 because we extract the "urgent" layer to the extras
        shape = (int(layers - 1), int(width), int(height))
        super().__init__(
            n_agents=self._mdp.num_players,
            action_space=DiscreteSpace(
                Action.NUM_ACTIONS,
                labels=[Action.ACTION_TO_CHAR[a] for a in Action.ALL_ACTIONS],
            ).repeat(self._mdp.num_players),
            observation_shape=shape,
            extras_shape=(2,),
            extras_meanings=["timestep", "urgent"],
            state_shape=shape,
            state_extras_shape=(2,),
            reward_space=ContinuousSpace.from_shape(1),
        )
        self.horizon = int(self._oenv.horizon)
        self._name_suffix = name_suffix
        self.first_delivery = first_delivery
        self._delivered = False

    @property
    def name(self):
        name = super().name
        if self._name_suffix is not None:
            return f"{name}-{self._name_suffix}"
        return name

    @property
    def state(self) -> OvercookedState:
        """Current state of the environment"""
        return self._oenv.state

    def set_state(self, state: State):
        raise NotImplementedError("Not yet implemented")

    @property
    def time_step(self):
        return self.state.timestep

    def _state_data(self):
        players_layers = self._mdp.lossless_state_encoding(self.state, horizon=self.horizon)
        state = np.array(players_layers, dtype=np.float32)
        # Use axes (agents, channels, height, width) instead of (agents, height, width, channels)
        state = np.transpose(state, (0, 3, 1, 2))
        # The last last layer is for "urgency", put it in the extras
        urgency = float(np.all(state[:, -1]))
        state = state[:, :-1]
        return state, urgency

    def get_state(self):
        data, is_urgent = self._state_data()
        return State(
            data[0],
            np.array([self.time_step / self.horizon, is_urgent], dtype=np.float32),
        )

    def get_observation(self) -> Observation:
        data, is_urgent = self._state_data()
        return Observation(
            data=data,
            available_actions=self.available_actions(),
            extras=np.array(
                [[self.time_step / self.horizon, is_urgent]] * self.n_agents,
                dtype=np.float32,
            ),
        )

    def available_actions(self):
        available_actions = np.full((self.n_agents, self.n_actions), False)
        actions = self._mdp.get_actions(self._oenv.state)
        for agent_num, agent_actions in enumerate(actions):
            for action in agent_actions:
                available_actions[agent_num, Action.ACTION_TO_INDEX[action]] = True
        return np.array(available_actions, dtype=np.bool)

    def _observation_and_state(self) -> tuple[Observation, State]:
        """Player zero's view is the global state. Keep arrays independent. @ai-generated"""
        obs = self.get_observation()
        return obs, State(obs.data[0].copy(), obs.extras[0].copy())

    def step(self, action) -> Step:
        """Resolve the joint action and encode the resulting position once. @ai-edited"""
        if self._delivered:
            raise RuntimeError("episode ended at the first valid delivery")
        if len(action) != self.n_agents:
            raise ValueError("expected one action per chef")
        if self.first_delivery:
            from overcooked.mdp import Recipe
            Recipe.configure(self._mdp.recipe_config)
        self.shaping_factor.update()
        np_actions = np.array(action)
        action = [Action.ALL_ACTIONS[a] for a in np_actions]
        if self.first_delivery:
            success = any(
                a == Action.INTERACT and player.has_object() and player.get_object().name == "soup"
                and player.get_object().recipe in self.state.all_orders
                and self._mdp.get_terrain_type_at_pos(Action.move_in_direction(player.position, player.orientation)) == "S"
                for player, a in zip(self.state.players, action)
            )
        _, reward, done, info = self._oenv.step(action, display_phi=self.n_agents == 2 and not self.first_delivery)

        if self.first_delivery:
            self._delivered = success
            info["success"] = self._delivered
            done = done or self._delivered
        reward += sum(info["shaped_r_by_agent"]) * self.shaping_factor
        obs, state = self._observation_and_state()
        return Step(
            np_actions,
            obs=obs,
            state=state,
            reward=np.array([reward], dtype=np.float32),
            done=done,
            truncated=False,
            info=info,
        )

    def reset(self, *, seed: Optional[int] = None):
        """Start a new episode with a shared encoding pass. @ai-edited"""
        if seed is not None:
            self.seed(seed)
        self._delivered = False
        self._oenv.reset()
        return self._observation_and_state()

    def __deepcopy__(self, _):
        """
        Note: a specific implementation is needed because `pygame.font.Font` objects are not deep-copiable by default.
        """
        mdp = deepcopy(self._mdp)
        copy = Overcooked(
            OvercookedEnv.from_mdp(mdp, horizon=self.horizon),
            deepcopy(self.shaping_factor),
            first_delivery=self.first_delivery,
        )
        return copy

    def __getstate__(self):
        return {
            "horizon": self.horizon,
            "mdp": self._mdp,
            "name": self.name,
            "schedule": self.shaping_factor,
            "first_delivery": self.first_delivery,
        }

    def __setstate__(self, state: dict[str, Any]):
        from overcooked.mdp import Recipe

        mdp = state["mdp"]
        Recipe.configure(mdp.recipe_config)
        self.__init__(
            OvercookedEnv.from_mdp(state["mdp"], horizon=state["horizon"]),
            shaping_factor=state["schedule"],
            first_delivery=state.get("first_delivery", False),
        )

    def get_image(self):
        if self._visualizer is None:
            from overcooked.visualization import StateVisualizer
            self._visualizer = StateVisualizer()
        rewards_dict = {}  # dictionary of details you want rendered in the UI
        for key, value in self._oenv.game_stats.items():
            if key in [
                "cumulative_shaped_rewards_by_agent",
                "cumulative_sparse_rewards_by_agent",
            ]:
                rewards_dict[key] = value

        image = self._visualizer.render_state(
            state=self._oenv.state,
            grid=self._mdp.terrain_mtx,
            hud_data=StateVisualizer.default_hud_data(self._oenv.state, **rewards_dict),
        )

        image = pygame.surfarray.array3d(image)
        image = np.flip(np.rot90(image, 3), 1)
        # Depending on the platform, the image may need to be converted to RGB
        if sys.platform in ("linux", "linux2"):
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR).astype(np.uint8)
        return image

    @staticmethod
    def from_layout(
        layout: str
        | Literal[
            "asymmetric_advantages",
            "asymmetric_advantages_tomato",
            "bonus_order_test",
            "bottleneck",
            "centre_objects",
            "centre_pots",
            "coordination_ring",
            "corridor",
            "counter_circuit",
            "counter_circuit_o_1order",
            "cramped_corridor",
            "cramped_room",
            "cramped_room_o_3orders",
            "cramped_room_single",
            "cramped_room_tomato",
            "five_by_five",
            "forced_coordination",
            "forced_coordination_tomato",
            "inverse_marshmallow_experiment",
            "large_room",
            "long_cook_time",
            "marshmallow_experiment_coordination",
            "marshmallow_experiment",
            "mdp_test",
            "m_shaped_s",
            "multiplayer_schelling",
            "pipeline",
            "scenario1_s",
            "scenario2",
            "scenario2_s",
            "scenario3",
            "scenario4",
            "schelling",
            "schelling_s",
            "simple_o",
            "simple_o_t",
            "simple_tomato",
            "small_corridor",
            "soup_coordination",
            "tutorial_0",
            "tutorial_1",
            "tutorial_2",
            "tutorial_3",
            "unident",
            "you_shall_not_pass",
        ],
        horizon: int = 400,
        reward_shaping_factor: float | Schedule = 1.0,
    ):
        mdp = OvercookedGridworld.from_layout_name(layout)
        return Overcooked(
            OvercookedEnv.from_mdp(mdp, horizon=horizon, info_level=0),
            reward_shaping_factor,
            layout,
        )

    @staticmethod
    def from_grid(
        grid: Sequence[
            Sequence[Literal["S", "P", "X", "O", "D", "T", "1", "2", " "] | str]
        ],
        horizon: int = 400,
        shaping_factor: float | Schedule = 1.0,
        layout_name: Optional[str] = None,
    ):
        """
        Create an Overcooked environment from a grid layout where
        - S is a serving location
        - P is a cooking pot
        - X is a counter
        - O is an onion dispenser
        - D is a dish dispenser
        - T is a tomato dispenser
        - 1 is a player 1 starting location
        - 2 is a player 2 starting location
        - ' ' is a walkable space

        If provided, `custom_name` is added to the environment name.
        """
        # It is necessary to add an explicit layout name because Overcooked saves some files under this
        # name. By default the name is a concatenation of the grid elements, which may include characters
        # such as white spaces, pipes ('|') and square brackets ('[' and ']') that are invalid Windows file paths.
        if layout_name is None:
            layout_name = "custom-layout"
        mdp = OvercookedGridworld.from_grid(
            grid, base_layout_params={"layout_name": layout_name}
        )
        return Overcooked(
            OvercookedEnv.from_mdp(mdp, horizon=horizon, info_level=0),
            shaping_factor,
            layout_name,
        )

    def __eq__(self, value: object) -> bool:
        if not isinstance(value, Overcooked):
            return False
        return (
            self._oenv == value._oenv
            and self.shaping_factor == value.shaping_factor
            and self.first_delivery == value.first_delivery
        )
