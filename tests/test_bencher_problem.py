"""Tests for fetching the metadata of Bencher problems."""

from collections.abc import Iterator
from concurrent import futures

import grpc
import numpy as np
import pytest
from bencherscaffold.protoclasses.bencher_pb2 import (
    BenchmarkMetadata,
    BenchmarkMetadataRequest,
    BenchmarkRequest,
    BenchmarkType,
    ConstraintType,
    EvaluationResult,
    ObjectiveSpec,
    ObjectiveValue,
    ValueType,
)
from bencherscaffold.protoclasses.bencher_pb2 import (
    ConstraintSpec as BencherConstraintSpec,
)
from bencherscaffold.protoclasses.bencher_pb2_grpc import (
    BencherServicer,
    add_BencherServicer_to_server,
)

from bo_arena.agents.random import Random
from bo_arena.arena import Arena
from bo_arena.problems import BencherProblem
from bo_arena.problems.input_space import ContinuousInputSpace
from bo_arena.problems.metadata import (
    BencherRunDefaults,
    ConstraintSpec,
    metadata_from_bencher,
)

RUN_DEFAULTS = BencherRunDefaults(
    default_n_initial_points=5, default_n_total_evaluations=20
)


def _benchmark_metadata(
    name: str = "problem",
    dimensions: int | None = 3,
    benchmark_type: int = BenchmarkType.PURELY_CONTINUOUS,
    n_objectives: int = 1,
    constraints: tuple[BencherConstraintSpec, ...] = (),
    *,
    stochastic: bool = False,
) -> BenchmarkMetadata:
    return BenchmarkMetadata(
        name=name,
        dimensions=dimensions,
        type=benchmark_type,
        objectives=[ObjectiveSpec(name=f"f{i}") for i in range(n_objectives)],
        constraints=constraints,
        stochastic=stochastic,
    )


class _FakeBencher(BencherServicer):
    """Bencher server with two problems, where evaluation returns the inputs' sum."""

    def get_benchmark_metadata(  # ruff: ignore[no-self-use]
        self, request: BenchmarkMetadataRequest, context: grpc.ServicerContext
    ) -> BenchmarkMetadata:
        if request.name == "rover":
            return _benchmark_metadata("rover", dimensions=60, stochastic=True)
        if request.name == "lasso-simple":
            return _benchmark_metadata("lasso-simple", dimensions=60)
        context.abort(grpc.StatusCode.NOT_FOUND, "Benchmark not found")
        raise AssertionError

    def evaluate_point(  # ruff: ignore[no-self-use]
        self,
        request: BenchmarkRequest,
        context: grpc.ServicerContext,  # ruff: ignore[unused-method-argument]
    ) -> EvaluationResult:
        total = sum(value.value for value in request.point.values)
        return EvaluationResult(objectives=[ObjectiveValue(name="f0", value=total)])


@pytest.fixture
def bencher_port() -> Iterator[int]:
    """Port of a running fake Bencher server."""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=1))
    add_BencherServicer_to_server(_FakeBencher(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    yield port
    server.stop(grace=None)


def test_metadata_is_fetched_from_server(bencher_port: int) -> None:
    """Problem properties come from the server, and budgets from the run defaults."""
    metadata = BencherProblem(name="rover", port=bencher_port).metadata

    assert metadata.input_dim == 60
    assert metadata.input_type == ValueType.CONTINUOUS
    assert metadata.stochastic
    assert metadata.default_n_initial_points == 30
    assert metadata.default_n_total_evaluations == 1000
    assert isinstance(metadata.input_space, ContinuousInputSpace)
    np.testing.assert_array_equal(metadata.input_space.lower_bounds, np.zeros(60))
    np.testing.assert_array_equal(metadata.input_space.upper_bounds, np.ones(60))


def test_evaluate_points_negates_objective(bencher_port: int) -> None:
    """Bencher minimizes, so objective values should be negated."""
    problem = BencherProblem(name="rover", port=bencher_port)
    data = problem.evaluate_points(np.full((2, 60), 0.5))
    np.testing.assert_allclose(data.objectives, [[-30.0], [-30.0]])


def test_explicit_metadata_does_not_contact_server(bencher_port: int) -> None:
    """Metadata passed by the user should be used as is."""
    metadata = metadata_from_bencher(_benchmark_metadata(), RUN_DEFAULTS)
    problem = BencherProblem(name="custom", metadata=metadata, port=bencher_port)
    assert problem.metadata is metadata


def test_problem_without_default_budget(bencher_port: int) -> None:
    """Problems without run defaults can be run once the budget is specified."""
    problem = BencherProblem(name="lasso-simple", port=bencher_port)
    agent = Random(problem_metadata=problem.metadata)

    with pytest.raises(ValueError, match="has no default budget"):
        Arena(problem=problem, agent=agent, seed=42, batch_size=1, n_initial_points=2)

    arena = Arena(
        problem=problem,
        agent=agent,
        seed=42,
        batch_size=1,
        n_initial_points=2,
        n_total_evaluations=4,
    )
    assert arena.run().observed_data.n == 4


@pytest.mark.parametrize(
    ("benchmark_metadata", "match"),
    [
        (
            _benchmark_metadata(benchmark_type=BenchmarkType.PURELY_BINARY),
            "PURELY_BINARY",
        ),
        (_benchmark_metadata(n_objectives=2), "2 objectives"),
        (_benchmark_metadata(dimensions=None), "dimensionality"),
    ],
)
def test_unsupported_problems_raise(
    benchmark_metadata: BenchmarkMetadata, match: str
) -> None:
    """Problems that bo-arena cannot run correctly should be rejected."""
    with pytest.raises(ValueError, match=match):
        metadata_from_bencher(benchmark_metadata, RUN_DEFAULTS)


def test_constraints_are_read_from_bencher_metadata() -> None:
    """Bounds and types should be kept, with absent bounds read as None, not zero."""
    benchmark_metadata = _benchmark_metadata(
        constraints=(
            BencherConstraintSpec(name="a", type=ConstraintType.INEQUALITY, upper=0.0),
            BencherConstraintSpec(name="b", type=ConstraintType.INEQUALITY, lower=1.0),
            BencherConstraintSpec(
                name="c", type=ConstraintType.EQUALITY, lower=-0.1, upper=0.1
            ),
        )
    )
    assert metadata_from_bencher(benchmark_metadata).constraints == (
        ConstraintSpec("a", ConstraintType.INEQUALITY, upper=0.0),
        ConstraintSpec("b", ConstraintType.INEQUALITY, lower=1.0),
        ConstraintSpec("c", ConstraintType.EQUALITY, lower=-0.1, upper=0.1),
    )
