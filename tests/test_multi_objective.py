"""Tests for objective metadata and multi-objective Arena runs."""

import numpy as np
import pytest
from bencherscaffold.protoclasses.bencher_pb2 import (
    BenchmarkMetadata,
    BenchmarkType,
    EvaluationResult,
    ObjectiveValue,
    ValueType,
)
from bencherscaffold.protoclasses.bencher_pb2 import (
    ObjectiveSpec as BencherObjectiveSpec,
)
from jaxtyping import Float, UInt32

from bo_arena.agents.random import Random
from bo_arena.arena import Arena
from bo_arena.problems import BencherProblem, Problem
from bo_arena.problems.input_space import ContinuousInputSpace
from bo_arena.problems.metadata import (
    ObjectiveSpec,
    ProblemMetadata,
    metadata_from_bencher,
)
from bo_arena.utils.dataset import Dataset

D = 3
_COST = ObjectiveSpec("cost", reference_point_coordinate=-2.0)
_MASS = ObjectiveSpec("mass", reference_point_coordinate=-1.0)


def _metadata(
    objectives: tuple[ObjectiveSpec, ...] = (_COST, _MASS),
) -> ProblemMetadata:
    return ProblemMetadata(
        input_dim=D,
        input_type=ValueType.CONTINUOUS,
        default_n_initial_points=4,
        default_n_total_evaluations=9,
        input_space=ContinuousInputSpace(
            lower_bounds=np.zeros(D), upper_bounds=np.ones(D)
        ),
        objectives=objectives,
    )


class _MultiObjectiveToy(Problem):
    """Maximise -x_0 and x_0 - 1."""

    def __init__(self) -> None:
        super().__init__("toy", _metadata())

    def evaluate_points(  # ruff: ignore[no-self-use]
        self,
        points: Float[np.ndarray, "N D"],
        seeds: UInt32[np.ndarray, " N"] | None = None,  # ruff: ignore[unused-method-argument]
    ) -> Dataset:
        objectives = np.stack((-points[:, 0], points[:, 0] - 1.0), axis=1)
        return Dataset(X=points, objectives=objectives)


class _RecordingAgent(Random):
    """Random agent that records the data it is told."""

    def __init__(self, problem_metadata: ProblemMetadata, **kwargs: object) -> None:
        super().__init__(problem_metadata, **kwargs)
        self.told: list[Dataset] = []

    def tell(self, data: Dataset, seed: int) -> None:  # ruff: ignore[unused-method-argument]
        self.told.append(data)

    def tell_initial_data(self, data: Dataset, seed: int) -> None:  # ruff: ignore[unused-method-argument]
        self.told.append(data)


class _SingleObjectiveAgent(Random):
    supports_multi_objective = False


class _FakeBencherClient:
    """Stand-in for BencherClient that returns a fixed EvaluationResult."""

    def __init__(self, objectives: list[tuple[str, float]]) -> None:
        self.objectives = objectives

    def evaluate_point(self, **kwargs: object) -> EvaluationResult:  # ruff: ignore[unused-method-argument]
        return EvaluationResult(
            objectives=[
                ObjectiveValue(name=name, value=value)
                for name, value in self.objectives
            ]
        )


def test_default_is_a_single_objective() -> None:
    """Single-objective problems should not need to specify their objective."""
    metadata = ProblemMetadata(
        input_dim=D,
        input_type=ValueType.CONTINUOUS,
        input_space=ContinuousInputSpace(
            lower_bounds=np.zeros(D), upper_bounds=np.ones(D)
        ),
    )
    assert metadata.n_objectives == 1
    assert metadata.objective_names == ("f0",)
    assert metadata.reference_point is None


def test_objective_properties_follow_spec_order() -> None:
    """Names and reference point should keep the order of the specs."""
    metadata = _metadata((_MASS, _COST))
    assert metadata.n_objectives == 2
    assert metadata.objective_names == ("mass", "cost")
    np.testing.assert_array_equal(metadata.reference_point, [-1.0, -2.0])


@pytest.mark.parametrize(
    ("objectives", "match"),
    [
        ((_COST, _COST), "Objective names must be unique"),
        ((_COST, ObjectiveSpec("mass")), r"missing for: \['mass'\]"),
    ],
)
def test_invalid_objectives_raise(
    objectives: tuple[ObjectiveSpec, ...], match: str
) -> None:
    """Duplicate or partially specified objectives should be rejected."""
    with pytest.raises(ValueError, match=match):
        _metadata(objectives)


def test_objectives_are_read_from_bencher_metadata() -> None:
    """Reference points should be negated, and absent ones read as None, not zero."""

    def convert(*objectives: BencherObjectiveSpec) -> tuple[ObjectiveSpec, ...]:
        return metadata_from_bencher(
            BenchmarkMetadata(
                name="problem",
                dimensions=D,
                type=BenchmarkType.PURELY_CONTINUOUS,
                objectives=objectives,
            )
        ).objectives

    assert convert(
        BencherObjectiveSpec(name="cost", reference_point_coordinate=2.0),
        BencherObjectiveSpec(name="mass", reference_point_coordinate=0.0),
    ) == (ObjectiveSpec("cost", -2.0), ObjectiveSpec("mass", 0.0))
    assert convert(BencherObjectiveSpec(name="f0")) == (ObjectiveSpec("f0"),)


def test_bencher_problem_orders_objectives_by_metadata() -> None:
    """Objectives should be matched by name, whatever order Bencher returns them in."""
    problem = BencherProblem(name="fake", metadata=_metadata())
    problem.bencher_client = _FakeBencherClient([("mass", 1.0), ("cost", 2.0)])
    data = problem.evaluate_points(np.zeros((2, D)))
    np.testing.assert_array_equal(data.objectives, [[-2.0, -1.0], [-2.0, -1.0]])


def test_single_objective_agent_rejected() -> None:
    """Agents without multi-objective support are rejected."""
    problem = _MultiObjectiveToy()
    agent = _SingleObjectiveAgent(problem_metadata=problem.metadata)
    with pytest.raises(ValueError, match="does not support multi-objective"):
        Arena(problem=problem, agent=agent, seed=0, batch_size=2)


def test_multi_objective_run() -> None:
    """All objectives should reach the agent and the result."""
    problem = _MultiObjectiveToy()
    agent = _RecordingAgent(problem_metadata=problem.metadata)
    result = Arena(problem=problem, agent=agent, seed=0, batch_size=2).run()
    objectives = result.observed_data.objectives

    assert objectives.shape == (9, 2)
    np.testing.assert_array_equal(
        np.concatenate([data.objectives for data in agent.told]), objectives
    )
