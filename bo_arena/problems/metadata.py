"""Problem metadata."""

from dataclasses import dataclass

import numpy as np
from bencherscaffold.protoclasses.bencher_pb2 import (
    BenchmarkMetadata,
    BenchmarkType,
    ConstraintType,
    ValueType,
)

from bo_arena.problems.input_space import ContinuousInputSpace, InputSpace


@dataclass(frozen=True)
class ConstraintSpec:
    """Specification of a single black-box constraint.

    A constraint value `c` is feasible when `lower <= c <= upper`, where `None`
    means unbounded on that side. For example:

    - `ConstraintSpec("stress", ConstraintType.INEQUALITY, upper=0.0)` encodes `c <= 0`.
    - `ConstraintSpec("mass", ConstraintType.INEQUALITY, lower=1.0)` encodes `c >= 1`.
    - `ConstraintSpec("balance", ConstraintType.EQUALITY, lower=-eps, upper=eps)`
      encodes the equality `c == 0` up to a tolerance `eps`.

    Feasibility depends only on the bounds. The type lets agents that treat equalities
    differently (e.g. augmented Lagrangian methods) tell an equality with a tolerance
    apart from a two-sided inequality.

    Args:
        name: Name of the constraint, unique within a problem.
        type: Type of the constraint, as a protobuf `ConstraintType` enum value
            (`ConstraintType.INEQUALITY` or `ConstraintType.EQUALITY`).
        lower: (Optional) lower bound on the constraint value.
        upper: (Optional) upper bound on the constraint value.

    Raises:
        ValueError: If the type is not an inequality or equality, neither bound is set,
            an equality does not have both bounds set, or the lower bound is greater
            than the upper bound.
    """

    name: str
    type: int  # protobuf ConstraintType enum (not a PEP-compliant type)
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self) -> None:
        """Checks that the type and bounds are valid."""
        if self.type not in {ConstraintType.INEQUALITY, ConstraintType.EQUALITY}:
            msg = (
                f"Constraint '{self.name}' must have type INEQUALITY or EQUALITY, got "
                f"{self.type}."
            )
            raise ValueError(msg)
        if self.lower is None and self.upper is None:
            msg = f"Constraint '{self.name}' must have at least one bound."
            raise ValueError(msg)
        if self.type == ConstraintType.EQUALITY and (
            self.lower is None or self.upper is None
        ):
            msg = (
                f"Constraint '{self.name}' is an equality constraint, so it must have "
                f"both a lower and an upper bound, got ({self.lower}, {self.upper})."
            )
            raise ValueError(msg)
        if (
            self.lower is not None
            and self.upper is not None
            and self.lower > self.upper
        ):
            msg = (
                f"Constraint '{self.name}' has lower bound {self.lower} > upper "
                f"bound {self.upper}."
            )
            raise ValueError(msg)


@dataclass(frozen=True)  # frozen=True makes them immutable
class ProblemMetadata:
    """Metadata that problems must provide.

    Args:
        input_dim: Dimensionality of the problem's input space.
        input_type: Type of the input variables, as a protobuf `ValueType` enum
            value (e.g. `ValueType.CONTINUOUS`).
        input_space: The problem's input space.
        default_n_initial_points: (Optional) default number of initial points to
            evaluate before the optimization loop starts. If None, it must be specified
            for each run.
        default_n_total_evaluations: (Optional) default total evaluation budget,
            including the initial points. If None, it must be specified for each run.
        stochastic: Whether the (unseeded) problem is stochastic, i.e. it can
            return different values when evaluated at the same point.
        constraints: Black-box constraint specifications, matched to the values in
            `Dataset.constraints` by name. Defaults to `()`, i.e. an unconstrained
            problem.

    Raises:
        ValueError: If two constraints have the same name.
    """

    input_dim: int
    input_type: int  # protobuf ValueType enum (not a PEP-compliant type)
    input_space: InputSpace
    default_n_initial_points: int | None = None
    default_n_total_evaluations: int | None = None
    stochastic: bool = False
    constraints: tuple[ConstraintSpec, ...] = ()

    def __post_init__(self) -> None:
        """Checks that the constraint names are unique."""
        constraint_names = self.constraint_names
        if len(set(constraint_names)) != len(constraint_names):
            duplicates = sorted({
                name for name in constraint_names if constraint_names.count(name) > 1
            })
            msg = f"Constraint names must be unique, got duplicates: {duplicates}."
            raise ValueError(msg)

    @property
    def n_constraints(self) -> int:
        """Number of black-box constraints (zero for an unconstrained problem)."""
        return len(self.constraints)

    @property
    def constraint_names(self) -> tuple[str, ...]:
        """Names of the constraints."""
        return tuple(spec.name for spec in self.constraints)


@dataclass(frozen=True)
class BencherRunDefaults:
    """Recommended budget for a Bencher problem, chosen by bo-arena.

    Everything else about a Bencher problem (e.g. its dimensionality and whether it is
    stochastic) is fetched from the Bencher server, see `metadata_from_bencher`.

    Args:
        default_n_initial_points: Default number of initial points to evaluate
            before the optimization loop starts.
        default_n_total_evaluations: Default total evaluation budget, including
            the initial points.
    """

    default_n_initial_points: int
    default_n_total_evaluations: int


BENCHER_RUN_DEFAULTS: dict[str, BencherRunDefaults] = {
    "lunarlander": BencherRunDefaults(
        default_n_initial_points=30, default_n_total_evaluations=500
    ),
    "robotpushing": BencherRunDefaults(
        default_n_initial_points=30, default_n_total_evaluations=500
    ),
    "mujoco-swimmer": BencherRunDefaults(
        default_n_initial_points=30, default_n_total_evaluations=500
    ),
    "mujoco-hopper": BencherRunDefaults(
        default_n_initial_points=30, default_n_total_evaluations=500
    ),
    "rover": BencherRunDefaults(
        default_n_initial_points=30, default_n_total_evaluations=1000
    ),
    "mujoco-walker": BencherRunDefaults(
        default_n_initial_points=30, default_n_total_evaluations=2000
    ),
    "mujoco-halfcheetah": BencherRunDefaults(
        default_n_initial_points=30, default_n_total_evaluations=2000
    ),
    "mopta08": BencherRunDefaults(
        default_n_initial_points=30, default_n_total_evaluations=1000
    ),
    "lasso-dna": BencherRunDefaults(
        default_n_initial_points=30, default_n_total_evaluations=1000
    ),
    "svm": BencherRunDefaults(
        default_n_initial_points=30, default_n_total_evaluations=1000
    ),
    "mujoco-ant": BencherRunDefaults(
        default_n_initial_points=30, default_n_total_evaluations=1000
    ),
    "mujoco-humanoid": BencherRunDefaults(
        default_n_initial_points=30, default_n_total_evaluations=1000
    ),
}


def metadata_from_bencher(
    benchmark_metadata: BenchmarkMetadata,
    run_defaults: BencherRunDefaults | None = None,
) -> ProblemMetadata:
    """Combine the metadata served by Bencher with bo-arena's run defaults.

    Args:
        benchmark_metadata: Metadata returned by the Bencher server.
        run_defaults: (Optional) bo-arena's recommended budget for the problem. If
            None, the budget must be specified for each run.

    Returns:
        Metadata for the problem.

    Raises:
        ValueError: If bo-arena does not support the problem (i.e. it is not purely
            continuous, does not have exactly one objective, or does not have a fixed
            dimensionality), or if any of its constraints are invalid (see
            `ConstraintSpec`).
    """
    name = benchmark_metadata.name
    if benchmark_metadata.type != BenchmarkType.PURELY_CONTINUOUS:
        type_name = BenchmarkType.Name(benchmark_metadata.type)
        msg = (
            f"Problem '{name}' has type {type_name}, but only PURELY_CONTINUOUS "
            "problems are currently supported."
        )
        raise ValueError(msg)
    if len(benchmark_metadata.objectives) != 1:
        msg = (
            f"Problem '{name}' has {len(benchmark_metadata.objectives)} objectives, "
            "but only single-objective problems are currently supported."
        )
        raise ValueError(msg)

    if not benchmark_metadata.HasField("dimensions"):
        msg = (
            f"Problem '{name}' does not have a fixed dimensionality, but only problems "
            "with a fixed dimensionality are currently supported."
        )
        raise ValueError(msg)

    constraints = tuple(
        ConstraintSpec(
            name=spec.name,
            type=spec.type,
            # Absent bounds would otherwise be read as 0.0, the protobuf default.
            lower=spec.lower if spec.HasField("lower") else None,
            upper=spec.upper if spec.HasField("upper") else None,
        )
        for spec in benchmark_metadata.constraints
    )

    input_dim = benchmark_metadata.dimensions
    return ProblemMetadata(
        input_dim=input_dim,
        input_type=ValueType.CONTINUOUS,
        default_n_initial_points=(
            run_defaults.default_n_initial_points if run_defaults else None
        ),
        default_n_total_evaluations=(
            run_defaults.default_n_total_evaluations if run_defaults else None
        ),
        # Bencher takes inputs in [0, 1] and rescales them to the native domain.
        input_space=ContinuousInputSpace(
            lower_bounds=np.zeros(input_dim),
            upper_bounds=np.ones(input_dim),
        ),
        stochastic=benchmark_metadata.stochastic,
        constraints=constraints,
    )


SYNTHETIC_PROBLEM_METADATA: dict[str, ProblemMetadata] = {
    "hartmann6d_embed_dim_100": ProblemMetadata(
        input_dim=100,
        input_type=ValueType.CONTINUOUS,
        default_n_initial_points=20,
        default_n_total_evaluations=200,
        input_space=ContinuousInputSpace(
            lower_bounds=np.zeros(100),
            upper_bounds=np.ones(100),
        ),
    ),
    "hartmann6d_embed_dim_300": ProblemMetadata(
        input_dim=300,
        input_type=ValueType.CONTINUOUS,
        default_n_initial_points=20,
        default_n_total_evaluations=500,
        input_space=ContinuousInputSpace(
            lower_bounds=np.zeros(300),
            upper_bounds=np.ones(300),
        ),
    ),
    "ackley_dim_100": ProblemMetadata(
        input_dim=100,
        input_type=ValueType.CONTINUOUS,
        default_n_initial_points=30,
        default_n_total_evaluations=1000,
        input_space=ContinuousInputSpace(
            lower_bounds=np.zeros(100),
            upper_bounds=np.ones(100),
        ),
    ),
    "michalewicz_dim_100": ProblemMetadata(
        input_dim=100,
        input_type=ValueType.CONTINUOUS,
        default_n_initial_points=30,
        default_n_total_evaluations=1000,
        input_space=ContinuousInputSpace(
            lower_bounds=np.zeros(100),
            upper_bounds=np.ones(100),
        ),
    ),
    "styblinski_tang_dim_100": ProblemMetadata(
        input_dim=100,
        input_type=ValueType.CONTINUOUS,
        default_n_initial_points=30,
        default_n_total_evaluations=1000,
        input_space=ContinuousInputSpace(
            lower_bounds=np.zeros(100),
            upper_bounds=np.ones(100),
        ),
    ),
}
