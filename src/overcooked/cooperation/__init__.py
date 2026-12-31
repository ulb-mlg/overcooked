"""Cooperation tasks with deterministic starts and a single onion order."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from random import Random

import marlcoop as coop

from .. import Action, Overcooked, OvercookedEnv, OvercookedGridworld, Recipe
from .assistance import ConstructiveInterdependence, CounterHandover
from .generation import partitioned_grid

__all__ = [
    "ConstructiveInterdependence",
    "CounterHandover",
    "KitchenSampler",
    "KitchenTask",
    "PartitionedKitchenSampler",
]


@dataclass
class _Item:
    holders: list[int]
    transfers: set[coop.Help] = field(default_factory=set)
    ingredients: set[coop.Help] = field(default_factory=set)

    def productive(self):
        if len(set(self.holders)) != len(self.holders):
            return set()
        return self.ingredients | self.transfers


class KitchenTask:
    """A fixed kitchen ending on the first valid delivery. Plans use MARLEnv action indices."""

    def __init__(
        self, mdp: OvercookedGridworld, assistance: CounterHandover | None = None
    ):
        self.mdp = mdp
        self.n_agents = mdp.num_players
        self.assistance = (
            assistance if assistance is not None else ConstructiveInterdependence()
        )
        if type(self.assistance) not in (CounterHandover, ConstructiveInterdependence):
            raise ValueError("unsupported assistance function")
        if (
            mdp.start_state is not None
            or mdp.get_tomato_dispenser_locations()
            or len(mdp.start_all_orders) != 1
        ):
            raise ValueError(
                "requires empty deterministic starts, onion dispensers only and one recipe"
            )
        ingredients = mdp.start_all_orders[0]["ingredients"]
        self.onions = len(ingredients)
        conf = mdp.recipe_config
        self.cook_time = conf.get("cook_time", 20)
        if (
            set(ingredients) != {"onion"}
            or not 1 <= self.onions <= 3
            or conf.get("max_num_ingredients", 3) != 3
            or "recipe_times" in conf
            or "onion_time" in conf
            or type(self.cook_time) is not int
            or self.cook_time < 1
        ):
            raise ValueError(
                "expected one fixed onion recipe and a positive integer cooking time"
            )

    @classmethod
    def from_grid(
        cls,
        rows: Sequence[str],
        *,
        onions: int = 3,
        cook_time: int = 20,
        assistance: CounterHandover | None = None,
    ):
        if type(onions) is not int or not 1 <= onions <= 3:
            raise ValueError("use one to three onions")
        mdp = OvercookedGridworld.from_grid(
            rows,
            base_layout_params={
                "start_all_orders": [{"ingredients": ["onion"] * onions}],
                "cook_time": cook_time,
            },
        )
        return cls(mdp, assistance)

    @property
    def rows(self) -> tuple[str, ...]:
        """Initial grid including player IDs, suitable for from_grid. @ai-generated"""
        grid = [list(row) for row in self.mdp.terrain_mtx]
        for player, (x, y) in enumerate(self.mdp.start_player_positions, 1):
            grid[y][x] = str(player)
        return tuple("".join(row) for row in grid)

    def environment(self, horizon: int):
        Recipe.configure(self.mdp.recipe_config)
        return Overcooked(
            OvercookedEnv.from_mdp(self.mdp, horizon=horizon, info_level=0),
            shaping_factor=0,
            first_delivery=True,
        )

    def encode_bounded(self, model: coop.Model, horizon: int):
        from .encoding import encode

        return encode(self, model, horizon)

    def analyse(self, trajectory):
        """Replay the actual MDP. Preserve player order for same-step drops and pickups."""
        Recipe.configure(self.mdp.recipe_config)
        state = self.mdp.get_standard_start_state()
        counters = {}
        pots = {p: set() for p in self.mdp.get_pot_locations()}
        hands: list[_Item | None] = [None] * self.n_agents
        events = set()
        done = False
        for t, actions in enumerate(getattr(trajectory, "actions", trajectory), 1):
            if (
                done
                or len(actions) != self.n_agents
                or any(not 0 <= a < Action.NUM_ACTIONS for a in actions)
            ):
                raise ValueError("invalid joint action or action after success")
            joint = [Action.ALL_ACTIONS[a] for a in actions]
            nxt, _ = self.mdp.get_state_transition(state, joint)
            for i, (before, after) in enumerate(zip(state.players, nxt.players)):
                if joint[i] != Action.INTERACT:
                    continue
                p = Action.move_in_direction(before.position, before.orientation)
                cell = self.mdp.get_terrain_type_at_pos(p)
                item = hands[i]
                if before.has_object() and item is None:
                    raise RuntimeError("missing item provenance")
                if not before.has_object() and after.has_object():
                    if cell == "X":
                        received, giver, drop = counters.pop(p)
                        hands[i] = received
                        if giver != i:
                            event = coop.Help(
                                giver,
                                i,
                                drop if self.assistance.timestamp == "drop" else t,
                            )
                            received.holders.append(i)
                            received.transfers.add(event)
                            if not isinstance(
                                self.assistance, ConstructiveInterdependence
                            ):
                                events.add(event)
                    else:
                        hands[i] = _Item([i])
                elif item is not None and not after.has_object():
                    if cell == "X":
                        counters[p] = (item, i, t)
                    elif cell == "P":
                        pots[p].update(item.productive())
                    elif cell == "S" and before.get_object().recipe in state.all_orders:
                        done = True
                        if isinstance(self.assistance, ConstructiveInterdependence):
                            events.update(item.productive())
                    hands[i] = None
                elif (
                    cell == "P"
                    and item is not None
                    and before.get_object().name == "dish"
                    and after.get_object().name == "soup"
                ):
                    hands[i] = _Item([i], ingredients=pots[p] | item.productive())
                    pots[p] = set()
            state = nxt
        return coop.TCG(self.n_agents, events)


@dataclass(frozen=True)
class KitchenSampler:
    """Resample all chef starts on a fixed kitchen geometry, preserving equipment."""

    rows: tuple[str, ...]
    onions: int = 3
    cook_time: int = 20
    assistance: CounterHandover = field(default_factory=ConstructiveInterdependence)

    def __call__(self, rng):
        rows = [list(row) for row in self.rows]
        starts = []
        free = []
        for i, row in enumerate(rows):
            for j, c in enumerate(row):
                if c.isdigit():
                    starts.append(c)
                    row[j] = " "
                if row[j] == " ":
                    free.append((i, j))
        for digit, (i, j) in zip(starts, rng.sample(free, len(starts))):
            rows[i][j] = digit
        return KitchenTask.from_grid(
            ["".join(row) for row in rows],
            onions=self.onions,
            cook_time=self.cook_time,
            assistance=self.assistance,
        )


@dataclass(frozen=True)
class PartitionedKitchenSampler:
    """Propose deterministic three-chef kitchens for marlcoop.generate.

    Sample one of five routing sketches, then vary equipment, floor
    cells, player IDs and orientation. Neither solvability nor a particular
    profile follows from a sketch. Certify the resulting tasks at the horizon
    used in the experiment. The default objective is one quick onion soup,
    with counter handovers credited on drop even in unsuccessful episodes.

    @ai-generated
    """

    side: int = 7
    onions: int = 1
    cook_time: int = 2
    assistance: CounterHandover = field(default_factory=CounterHandover)

    def __call__(self, rng: Random) -> KitchenTask:
        """Sample a new initial grid using only the supplied RNG. @ai-generated"""
        if self.side < 7:
            raise ValueError("the kitchen must be at least 7 by 7")
        return KitchenTask.from_grid(
            partitioned_grid(rng, self.side),
            onions=self.onions,
            cook_time=self.cook_time,
            assistance=self.assistance,
        )
