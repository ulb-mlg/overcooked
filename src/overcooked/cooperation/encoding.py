"""Boolean dynamics for a fixed onion kitchen, with ordered interactions and simultaneous movement."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import NamedTuple, Protocol

import marlcoop as coop

from ..mdp import OvercookedGridworld
from ..mdp.actions import Action, Direction
from .assistance import ConstructiveInterdependence, CounterHandover


class Kitchen(Protocol):
    n_agents: int
    mdp: OvercookedGridworld
    assistance: CounterHandover
    cook_time: int
    onions: int


class Interaction(NamedTuple):
    t: int
    chef: int
    cell: tuple[int, int]
    kind: str
    flag: int


def _update(m, old, flag, new):
    """Conditional update of a sparse one-hot value."""
    if flag == m.false:
        return old
    if flag == m.true:
        return new
    return {
        k: x
        for k in old.keys() | new.keys()
        if (x := m.choose(flag, new.get(k, m.false), old.get(k, m.false))) != m.false
    }


def _map(m, states, transform):
    groups = defaultdict(list)
    for k, v in states.items():
        groups[transform(k)].append(v)
    return {k: m.any(xs) for k, xs in groups.items()}


class _Kitchen:
    def __init__(self, task, m):
        self.task = task
        self.m = m
        self.positions = [{p: m.true} for p in task.mdp.start_player_positions]
        self.facing: list[dict[tuple[int, int], int]] = [
            {Direction.NORTH: m.true} for _ in self.positions
        ]
        self.hands: list[dict[str | None, int]] = [
            {None: m.true} for _ in self.positions
        ]
        self.counters = {p: {None: m.true} for p in task.mdp.get_counter_locations()}
        # Each pot is (onion count, elapsed cooking ticks), with -1 for idle.
        self.pots = {p: {(0, -1): m.true} for p in task.mdp.get_pot_locations()}
        self.log = []
        self.done = m.false

    def interact(self, i, action, t):
        """Resolve a chef's interaction against the state left by earlier chefs."""
        m = self.m
        targets = defaultdict(list)
        for pos, x in self.positions[i].items():
            for d, y in self.facing[i].items():
                p = Action.move_in_direction(pos, d)
                if self.task.mdp.get_terrain_type_at_pos(p) != " ":
                    targets[p].append(m.all([action, x, y]))
        for p, values in targets.items():
            cell = self.task.mdp.get_terrain_type_at_pos(p)
            use = m.any(values)
            hand = self.hands[i]
            empty = hand.get(None, m.false)

            def record(kind, *conditions, use=use, p=p):
                flag = m.all([use, *conditions])
                if flag != m.false:
                    self.log.append(Interaction(t, i, p, kind, flag))
                return flag

            if cell in "OD":
                supply = record("supply", empty)
                hand = _update(
                    m, hand, supply, {"onion" if cell == "O" else "dish": m.true}
                )
            elif cell == "X":
                counter = self.counters[p]
                free = counter.get(None, m.false)
                drop = record("drop", -empty, free)
                take = record("take", empty, -free)
                swap = m.any([drop, take])
                self.counters[p] = _update(m, counter, swap, hand)
                hand = _update(m, hand, swap, counter)
            elif cell == "P":
                pot = self.pots[p]
                room = m.any(v for (n, tick), v in pot.items() if tick < 0 and n < 3)
                add = record("add", hand.get("onion", m.false), room)
                idle = m.any(v for (n, tick), v in pot.items() if tick < 0 and n > 0)
                start = (
                    m.false if self.task.mdp.old_dynamics else m.all([use, empty, idle])
                )
                ready = m.any(
                    v for (_, tick), v in pot.items() if tick == self.task.cook_time
                )
                plate = record("plate", hand.get("dish", m.false), ready)
                good = pot.get((self.task.onions, self.task.cook_time), m.false)
                hand = _update(m, hand, add, {None: m.true})
                hand = _update(m, hand, plate, {"good": good, "bad": -good})
                # The guards already exclude full pots and empty starts. Keep
                # impossible branches out of the state space as well.
                more = {
                    (n + 1, -1): v for (n, tick), v in pot.items() if tick < 0 and n < 3
                }
                cooking = {
                    (n, 0): v for (n, tick), v in pot.items() if tick < 0 and n > 0
                }
                pot = _update(m, pot, add, more)
                pot = _update(m, pot, start, cooking)
                self.pots[p] = _update(m, pot, plate, {(0, -1): m.true})
            elif cell == "S":
                delivered = record("serve", hand.get("good", m.false))
                discard = record("discard", hand.get("bad", m.false))
                self.done = m.any([self.done, delivered])
                hand = _update(m, hand, m.any([delivered, discard]), {None: m.true})
            self.hands[i] = hand

    def move(self, actions):
        m = self.m
        guesses = []
        for i, row in enumerate(actions):
            options = defaultdict(list)
            for x, flag in self.positions[i].items():
                for a, v in zip(Action.ALL_ACTIONS, row):
                    target, _ = self.task.mdp._move_if_direction(x, Direction.NORTH, a)
                    options[target].append(m.all([flag, v]))
            guesses.append({x: m.any(flags) for x, flags in options.items()})
            unchanged = m.any(row[4:])
            self.facing[i] = {
                d: m.any([v, m.all([unchanged, self.facing[i].get(d, m.false)])])
                for d, v in zip(Direction.ALL_DIRECTIONS, row)
            }

        def overlap(a, b):
            return m.any(m.all([a[p], b[p]]) for p in a.keys() & b.keys())

        conflicts = []
        for i, j in combinations(range(len(guesses)), 2):
            conflicts.append(overlap(guesses[i], guesses[j]))
            conflicts.append(
                m.all(
                    [
                        overlap(guesses[i], self.positions[j]),
                        overlap(guesses[j], self.positions[i]),
                    ]
                )
            )
        # Any collision cancels everyone's translation, but turns still happen.
        blocked = m.any(conflicts)
        self.positions = [
            _update(m, new, blocked, old) for old, new in zip(self.positions, guesses)
        ]

    def tick(self):
        def advance(key):
            n, elapsed = key
            if self.task.mdp.old_dynamics and n == 3 and elapsed < 0:
                elapsed = 0
            return n, min(self.task.cook_time, elapsed + 1) if elapsed >= 0 else -1

        self.pots = {p: _map(self.m, pot, advance) for p, pot in self.pots.items()}


def _assistance(task, m, log):
    """Follow owners forward and delivery dependencies backward through the same interactions.

    A new object starts at a dispenser or at plating. Revisiting a previous holder
    invalidates that object's chain. An unused pot or an invalid order gives no credit.
    """
    agents = range(task.n_agents)
    constructive = isinstance(task.assistance, ConstructiveInterdependence)
    # Keep one flag per earlier holder and one for a return on this object's path.
    empty = [m.false] * (task.n_agents + 1)
    held = [empty] * task.n_agents
    counters = {}
    last = {}
    eligible = {}
    donors = {}
    for idx, (_, i, p, kind, v) in enumerate(log):

        def select(new, old, v=v):
            return [m.choose(v, a, b) for a, b in zip(new, old)]

        if kind == "drop":
            history = held[i].copy()
            history[i] = m.true
            counters[p] = select(history, counters.get(p, empty))
            last[p] = select(
                [m.true if i == j else m.false for j in agents],
                last.get(p, [m.false] * task.n_agents),
            )
        elif kind == "take":
            donors[idx] = last.get(p, [m.false] * task.n_agents)
            history = counters.get(p, empty).copy()
            history[-1] = m.any([history[-1], m.all([history[i], -donors[idx][i]])])
            held[i] = select(history, held[i])
        else:
            eligible[idx] = -held[i][-1]
            held[i] = select(empty, held[i])

    needed = [m.false] * task.n_agents
    pots = defaultdict(lambda: m.false)
    recipient = {}
    for idx in reversed(range(len(log))):
        t, i, p, kind, v = log[idx]
        if kind == "take":
            used = needed[i] if constructive else m.true
            if task.assistance.timestamp == "pickup":
                for j in agents:
                    if i != j:
                        m.help(j, i, t, m.all([v, used, donors[idx][j]]))
            for j in agents:
                recipient[p, j] = m.choose(
                    v, used if i == j else m.false, recipient.get((p, j), m.false)
                )
            needed[i] = m.all([-v, needed[i]])
        elif kind == "drop":
            for j in agents:
                if i != j and task.assistance.timestamp == "drop":
                    m.help(i, j, t, m.all([v, recipient.get((p, j), m.false)]))
            used = m.any(recipient.get((p, j), m.false) for j in agents)
            needed[i] = m.choose(v, used, needed[i])
            for j in agents:
                recipient[p, j] = m.all([-v, recipient.get((p, j), m.false)])
        elif kind == "plate":
            pots[p] = m.choose(v, needed[i], pots[p])
            needed[i] = m.choose(v, m.all([needed[i], eligible[idx]]), needed[i])
        elif kind == "add":
            needed[i] = m.choose(v, m.all([pots[p], eligible[idx]]), needed[i])
        elif kind == "serve":
            needed[i] = m.choose(v, eligible[idx], needed[i])
        else:
            needed[i] = m.all([-v, needed[i]])


def encode(task: Kitchen, m: coop.Model, horizon: int, *, fixed=None):
    kitchen = _Kitchen(task, m)
    history = []
    for t in range(1, horizon + 1):
        actions = [[m.var() for _ in Action.ALL_ACTIONS] for _ in range(task.n_agents)]
        history.append((kitchen.done, actions))
        if fixed is not None:
            for row, index in zip(actions, fixed[t - 1]):
                m.require(row[index])
        for row in actions:
            m.require(m.exactly_one(row))
            # Terminal padding cannot add a transfer or change the delivered soup.
            m.add_clause([-kitchen.done, row[Action.ACTION_TO_INDEX[Action.STAY]]])
        for i, row in enumerate(actions):
            kitchen.interact(i, row[Action.ACTION_TO_INDEX[Action.INTERACT]], t)
        kitchen.move(actions)
        kitchen.tick()
    m.require(kitchen.done)
    _assistance(task, m, kitchen.log)

    def decode(assignment: coop.Assignment):
        plan = []
        for done, actions in history:
            if assignment[done]:
                break
            plan.append(
                tuple(
                    next(i for i, v in enumerate(row) if assignment[v])
                    for row in actions
                )
            )
        return plan

    return decode
