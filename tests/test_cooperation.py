import marlcoop as coop
import pytest

from overcooked import Overcooked

from overcooked.cooperation import (
    ConstructiveInterdependence,
    CounterHandover,
    KitchenTask,
)

GRID = ["XOXPX", "X1X2D", "XXXSX"]
# Chef 1 obtains an onion, turns east and drops it. Chef 2 faces west and picks up.
TRANSFER = [(5, 3), (2, 4), (5, 4), (4, 5)]
# Turn to pot, insert onion, start cooking, pick up a dish, plate and serve.
FINISH = [(4, a) for a in (0, 5, 5, 2, 5, 0, 5, 1, 5)]


def kitchen(assistance=None):
    return KitchenTask.from_grid(GRID, onions=1, cook_time=2, assistance=assistance)


def test_three_chefs():
    env = Overcooked.from_grid(
        ["XXSPDXX", "X  1  X", "X  X  X", "O3    O", "X  X  X", "X  2  X", "XXDPSXX"]
    )
    obs, state = env.reset()
    assert obs.data.shape == (3, 30, 7, 7)
    assert state.data.shape == (30, 7, 7)
    assert len(env.step([4] * 3).info["agent_infos"]) == 3


@pytest.mark.parametrize("when,t", [("drop", 3), ("pickup", 4)])
def test_delayed(when, t):
    task = kitchen(ConstructiveInterdependence(when))
    assert not task.analyse(TRANSFER).events
    assert task.analyse(TRANSFER + FINISH).events == (coop.Help(0, 1, t),)
    assert kitchen(CounterHandover(when)).analyse(TRANSFER).events == (
        coop.Help(0, 1, t),
    )
    env = task.environment(20)
    env.reset()
    for a in TRANSFER + FINISH:
        step = env.step(a)
    assert step.done and step.info["success"]


def test_certification():
    task = kitchen()
    cert = coop.certify(task, coop.asym(), 13)
    assert cert.requires
    assert task.analyse(cert.witness).satisfies(coop.asym())
    assert not coop.Solver(task, 5).certify(coop.coop()).solvable


def test_counter_returns_do_not_manufacture_constructive_help():
    returned = TRANSFER + [(4, 5), (5, 4), (5, 4), (4, 5)] + FINISH
    assert kitchen(CounterHandover()).analyse(returned).satisfies(coop.inter(2))
    assert not kitchen().analyse(returned).events
    # Successful gratuitous returns refute a requirement at the longer horizon.
    cert = coop.certify(kitchen(), coop.coop(), len(returned))
    assert cert.admits and not cert.requires
    assert not kitchen().analyse(cert.counterexample).events


@pytest.mark.parametrize(
    "grid,plan",
    [
        (GRID, TRANSFER + FINISH),
        # Player order allows a drop and a pickup on the same step.
        (GRID, TRANSFER[:2] + [(5, 5)] + FINISH),
        # Walk east to the dispenser, then turn north before interacting.
        (["XXOXPX", "X1 X2D", "XXXXSX"], [(2, 4), (0, 4)] + TRANSFER + FINISH),
    ],
)
def test_forced_plan_matches_symbolic_timestamps(grid, plan):
    for assistance in (
        ConstructiveInterdependence(),
        ConstructiveInterdependence("pickup"),
        CounterHandover(),
        CounterHandover("pickup"),
    ):
        task = KitchenTask.from_grid(grid, onions=1, cook_time=2, assistance=assistance)
        m = coop.Model(2)
        from overcooked.cooperation.encoding import encode

        decode = encode(task, m, len(plan), fixed=plan)
        assignment = m.solve()
        assert decode(assignment) == plan
        assert m.graph(assignment).events == task.analyse(plan).events


def test_default_recipe_tracks_all_three_onions_through_delivery():
    from overcooked.cooperation.encoding import encode

    task = KitchenTask.from_grid(GRID)
    transfer_and_insert = [(0, 3), (5, 4), (2, 4), (5, 4), (4, 5), (4, 0), (4, 5)]
    # Start cooking, collect a dish, face the pot and wait out the 20 ticks.
    cook = [(4, 5), (4, 2), (4, 5), (4, 0)] + [(4, 4)] * 16
    plan = transfer_and_insert * 3 + cook + [(4, 5), (4, 1), (4, 5)]
    expected = tuple(coop.Help(0, 1, t) for t in (4, 11, 18))
    assert task.analyse(plan).events == expected
    m = coop.Model(2)
    decode = encode(task, m, len(plan), fixed=plan)
    assignment = m.solve()
    assert assignment is not None and decode(assignment) == plan
    assert m.graph(assignment).events == expected


def test_invalid_and_partial_orders():
    with pytest.raises(ValueError):
        KitchenTask.from_grid(["XOTPXX", "X1X2DX", "XXXSXX"])
    # The same interactions cook only one onion. A larger order must not count.
    from overcooked.cooperation.encoding import encode

    m = coop.Model(2)
    plan = TRANSFER + FINISH
    encode(KitchenTask.from_grid(GRID, onions=3, cook_time=2), m, len(plan), fixed=plan)
    assert m.solve() is None


def test_three_chef_proof_and_replay():
    task = KitchenTask.from_grid(
        ["XOXPXXX", "X1X2D3X", "XXXSXXX"], onions=1, cook_time=2
    )
    cert = coop.certify(task, coop.asym(), 13)
    assert cert.requires
    assert task.analyse(cert.witness).satisfies(coop.asym())


def test_generation():
    from overcooked.cooperation import KitchenSampler

    tasks = coop.generate(
        KitchenSampler(tuple(GRID), onions=1, cook_time=2),
        coop.Requires(coop.coop()),
        horizon=13,
        size=2,
        seed=10,
        max_attempts=10,
        key=lambda task: tuple(task.mdp.start_player_positions),
    )
    assert len(tasks) == 2
