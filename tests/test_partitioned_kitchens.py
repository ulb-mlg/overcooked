"""Regression tests for the three-station kitchen sampler."""

from random import Random

import marlcoop as coop
import numpy as np
import pytest

from overcooked.cooperation import (
    ConstructiveInterdependence,
    CounterHandover,
    KitchenTask,
    PartitionedKitchenSampler,
)


def test_sampling_is_reproducible_and_varies_geometry():
    """Compare terrain independently from chef identities. @ai-generated"""
    sampler = PartitionedKitchenSampler()
    left, right = Random(23), Random(23)
    geometries = set()
    for _ in range(24):
        task = sampler(left)
        assert task.rows == sampler(right).rows
        assert task.assistance == CounterHandover("drop")
        assert task.n_agents == 3
        assert task.onions == 1 and task.cook_time == 2
        assert len(task.rows) == 7 and all(len(row) == 7 for row in task.rows)
        geometries.add(tuple("".join(row) for row in task.mdp.terrain_mtx))
    assert len(geometries) > 10


def test_custom_configuration():
    """Preserve the selected recipe and assistance rule across calls. @ai-generated"""
    sampler = PartitionedKitchenSampler(
        side=8, onions=2, cook_time=4, assistance=ConstructiveInterdependence("pickup")
    )
    task = sampler(Random(1))
    assert len(task.rows) == 8
    assert (task.onions, task.cook_time, task.assistance) == (2, 4, sampler.assistance)
    with pytest.raises(ValueError):
        PartitionedKitchenSampler(side=6)(Random(1))


@pytest.mark.parametrize(
    "index,profile",
    [
        (2, coop.div(2)),
        (4, coop.asym()),
        (5, coop.inter(2)),
        (7, coop.conv(2)),
        (18, coop.seq(2)),
    ],
)
def test_certified_kitchen_round_trip(index, profile):
    """Check all five canonical predicates and replay on reconstructed boards. @ai-generated"""
    task = PartitionedKitchenSampler()(Random((41 << 32) + index))
    solver = coop.Solver[object](task, horizon=15)
    assert coop.canonical(profile).holds(solver)
    plan = solver.solve()
    assert isinstance(plan, list) and plan
    restored = KitchenTask.from_grid(
        task.rows,
        onions=task.onions,
        cook_time=task.cook_time,
        assistance=task.assistance,
    )
    assert restored.rows == task.rows
    assert restored.analyse(plan).satisfies(profile)
    env = restored.environment(horizon=15)
    obs, state = env.reset()
    assert obs.data.shape == (3, 30, 7, 7)
    assert state.data.shape == (30, 7, 7)
    step = None
    for joint in plan:
        np.testing.assert_array_equal(state.data, env.get_state().data)
        np.testing.assert_array_equal(state.extras, env.get_state().extras)
        np.testing.assert_array_equal(obs.data, env.get_observation().data)
        assert not np.shares_memory(obs.data, state.data)
        assert not np.shares_memory(obs.extras, state.extras)
        step = env.step(joint)
        obs, state = step.obs, step.state
    assert step is not None and step.done and step.info["success"]
    np.testing.assert_array_equal(step.state.data, env.get_state().data)
