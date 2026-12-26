"""Arena for running BO experiments."""

import time
from dataclasses import dataclass
from logging import Logger

import numpy as np
from jaxtyping import Bool, Float, UInt32
from wandb import Run

from bo_arena.agents import AskTellAgent
from bo_arena.problems import Problem
from bo_arena.problems.input_space import ContinuousInputSpace
from bo_arena.utils.constraints import is_feasible, running_best_feasible
from bo_arena.utils.dataset import Dataset
from bo_arena.utils.miscellaneous import (
    generate_seed,
    seed_everything,
)


@dataclass
class RunResult:
    """Result of an Arena run.

    Args:
        observed_data: The dataset of all observed points.
        ask_times: Wall-clock time (seconds) for each agent.ask() call.
        tell_times: Wall-clock time (seconds) for each agent.tell() call.
        eval_times: Wall-clock time (seconds) for each problem.evaluate_points() call.
    """

    observed_data: Dataset
    ask_times: list[float]
    tell_times: list[float]
    eval_times: list[float]


class Arena:
    """Arena for running BO experiments.

    Note that problems are assumed to be maximization problems, following the same
    convention as in BoTorch.

    Agents operate in the unit hypercube [0, 1]^D: the Arena maps points returned by
    the agent into the problem's input space, and maps observed points back to the
    unit hypercube before passing them to the agent. Observed data is stored in the
    problem's input space.

    For constrained problems (see `ProblemMetadata.constraints`), the logged
    "best observation" is the best feasible observation, and is NaN until a feasible
    point has been observed.

    For multi-objective problems (see `ProblemMetadata.objectives`), there is no single
    best observation, so only the value of each objective is logged.

    Args:
        problem: The problem to run.
        agent: The BO agent to use for optimization.
        seed: Random seed for reproducibility.
        batch_size: Number of points to evaluate in each BO iteration.
        n_initial_points: (Optional) number of initial points to sample - if None, uses
            the problem's default.
        n_total_evaluations: (Optional) number of total evaluations - if None, uses the
            problem's default.
        logger: (Optional) logger for logging information.
        wandb_run: (Optional) WandB run to use for logging.

    Raises:
        TypeError: If the problem's input space is not a `ContinuousInputSpace`.
        ValueError: If the number of initial points or total evaluations is None and
            the problem has no default for it, or if the problem is constrained or
            multi-objective but the agent does not support this.
    """

    def __init__(
        self,
        problem: Problem,
        agent: AskTellAgent,
        seed: int,
        batch_size: int,
        n_initial_points: int | None = None,
        n_total_evaluations: int | None = None,
        logger: Logger | None = None,
        wandb_run: Run | None = None,
    ) -> None:
        self.problem = problem
        self.agent = agent
        self._key = np.random.SeedSequence(seed)
        self._has_run = False

        if n_initial_points is None:
            self.n_initial_points = problem.metadata.default_n_initial_points
        else:
            self.n_initial_points = n_initial_points

        if n_total_evaluations is None:
            self.n_total_evaluations = problem.metadata.default_n_total_evaluations
        else:
            self.n_total_evaluations = n_total_evaluations

        if self.n_initial_points is None or self.n_total_evaluations is None:
            msg = (
                f"Problem '{problem}' has no default budget, so both n_initial_points "
                "and n_total_evaluations must be specified."
            )
            raise ValueError(msg)

        self.input_space = problem.metadata.input_space
        if not isinstance(self.input_space, ContinuousInputSpace):
            msg = (
                "Only continuous input spaces are currently supported, got "
                f"{type(self.input_space).__name__}."
            )
            raise TypeError(msg)

        self.constraint_specs = problem.metadata.constraints
        self.constrained = problem.metadata.n_constraints > 0
        if self.constrained and not agent.supports_constraints:
            msg = (
                f"Problem '{problem}' has {problem.metadata.n_constraints} "
                f"constraints, but agent '{agent}' does not support constraints."
            )
            raise ValueError(msg)

        self.multi_objective = problem.metadata.n_objectives > 1
        if self.multi_objective and not agent.supports_multi_objective:
            msg = (
                f"Problem '{problem}' has {problem.metadata.n_objectives} objectives, "
                f"but agent '{agent}' does not support multi-objective problems."
            )
            raise ValueError(msg)

        self.batch_size = batch_size
        self.logger = logger
        self.wandb_run = wandb_run
        self.observed_data = Dataset(
            X=np.empty((0, self.problem.metadata.input_dim), dtype=np.float64),
            objectives=np.empty((0, problem.metadata.n_objectives), dtype=np.float64),
            constraints={
                name: np.empty(0, dtype=np.float64)
                for name in self.problem.metadata.constraint_names
            },
        )

    def _evaluate(
        self, points: Float[np.ndarray, "N D"], seeds: UInt32[np.ndarray, " N"]
    ) -> Dataset:
        """Evaluate points on the problem, returning float64 data.

        Args:
            points: Points to evaluate.
            seeds: Seeds, one per point, passed to the problem for evaluation.

        Returns:
            Dataset containing the evaluated points and their objective and
            (optionally) constraint values.
        """
        data = self.problem.evaluate_points(points, seeds)
        return Dataset(
            X=data.X.astype(np.float64),
            objectives=data.objectives.astype(np.float64),
            constraints={
                name: values.astype(np.float64)
                for name, values in data.constraints.items()
            },
        )

    def _to_unit(self, data: Dataset) -> Dataset:
        """Map a dataset's inputs to the unit hypercube for passing to the agent.

        Args:
            data: Dataset with inputs in the problem's input space.

        Returns:
            Dataset with inputs in [0, 1]^D.
        """
        return Dataset(
            X=self.input_space.to_unit(data.X),
            objectives=data.objectives,
            constraints=data.constraints,
        )

    def _from_unit(self, points: Float[np.ndarray, "N D"]) -> Float[np.ndarray, "N D"]:
        """Map points returned by the agent from the unit hypercube to the input space.

        Args:
            points: Points returned by the agent.

        Returns:
            Points in the problem's input space, as float64.

        Raises:
            ValueError: If any point lies outside [0, 1]^D (or is NaN).
        """
        points = points.astype(np.float64)
        if not np.all((points >= 0.0) & (points <= 1.0)):
            msg = (
                f"Agent '{self.agent}' returned points outside the unit hypercube "
                f"(min={np.nanmin(points)}, max={np.nanmax(points)}, "
                f"any NaN={bool(np.isnan(points).any())})."
            )
            raise ValueError(msg)
        return self.input_space.from_unit(points)

    def _log_points_to_wandb(
        self,
        start: int,
        batch_index: int,
        feasible: Bool[np.ndarray, " N"],
        times: dict[str, float] | None = None,
    ) -> None:
        """Log each observed point from index `start` onwards to WandB.

        Args:
            start: Index in the observed data of the first point to log.
            batch_index: Index of the batch the points belong to (0 for the initial
                points).
            feasible: Mask that is True for observed points satisfying all constraints.
            times: (Optional) wall-clock times (seconds) to log with each point.
        """
        if not self.multi_objective:
            best_feasible_obs_so_far = running_best_feasible(
                self.observed_data.objectives[:, 0], feasible
            )
        for iter in range(start, self.observed_data.n):
            log_entry = {
                "batch_index": batch_index,
                "iteration": iter,
                **(times or {}),
            }
            if self.multi_objective:
                for name, value in zip(
                    self.problem.metadata.objective_names,
                    self.observed_data.objectives[iter],
                    strict=True,
                ):
                    log_entry[f"objective/{name}"] = float(value)
            else:
                obs_val = float(self.observed_data.objectives[iter, 0])
                best_obs_val = float(best_feasible_obs_so_far[iter])
                log_entry["observation"] = obs_val
                log_entry["best_observation"] = best_obs_val
                log_entry["is_best_observation"] = (
                    bool(feasible[iter]) and obs_val == best_obs_val
                )
            if self.constrained:
                log_entry["is_feasible"] = bool(feasible[iter])
                for name, values in self.observed_data.constraints.items():
                    log_entry[f"constraint/{name}"] = float(values[iter])
            self.wandb_run.log(log_entry)

    def run(self) -> RunResult:  # ruff: ignore[too-many-statements]
        """Run the main BO loop.

        Runs the main Bayesian optimization loop, which consists of:
        1. Sampling initial points from the problem's input space and evaluating them.
        2. Iteratively asking the agent for new points to evaluate, evaluating them on
           the problem, and providing the observations back to the agent.

        If a logger is provided, logs information about each iteration, including
        the number of evaluations, times taken for each step, and (for single-objective
        problems) the best observation so far. If a WandB run is provided, logs detailed
        metrics for each evaluation.

        Seed derivation uses a tree structure rather than a chain. The master key is
        split into an init branch, a loop branch and an evaluation branch. Since
        ``SeedSequence.spawn(n+1)[:n]`` produces the same children as ``spawn(n)``, a
        new method can be added by increasing the spawn count without changing any
        previously derived seeds.

        Returns:
            A RunResult containing the observed data and per-iteration timing info.

        Raises:
            RuntimeError: If the method is called more than once on the same instance.
                This is to prevent non-deterministic behavior due to the internal state
                of the Arena (e.g. seed counter, agent) being modified across runs.
            RuntimeError: If the agent returns an empty batch from `ask`.
        """
        if self._has_run:
            msg = (
                "Arena.run() has already been called. Create a new Arena instance for "
                "each run."
            )
            raise RuntimeError(msg)
        self._has_run = True

        # Split master key into independent branches for init and loop phases.
        # Init-phase keys are spawned upfront so that each method gets a fixed
        # spawn index. Adding a new method means increasing the spawn count —
        # spawn(n+1)[:n] produces the same children as spawn(n).
        # Evaluation seeds are indexed by evaluation number rather than by iteration:
        # the seed for evaluation i is eval_key.generate_state(n)[i] for any n > i, so
        # it doesn't depend on the batch size or evaluation budget.
        init_key, loop_key, eval_key = self._key.spawn(3)
        gen_init_key, tell_init_key, global_gen_init_key, global_tell_init_key = (
            init_key.spawn(4)
        )

        # Sample initial points from the problem's input space and evaluate them.
        # Agents may override generate_initial_points to provide custom initialization.
        seed_everything(generate_seed(global_gen_init_key))
        seed = generate_seed(gen_init_key)
        custom_points = self.agent.generate_initial_points(self.n_initial_points, seed)
        if custom_points is not None:
            initial_points = self._from_unit(custom_points)
        else:
            initial_points = self.input_space.sample(self.n_initial_points, seed)
        eval_seeds = eval_key.generate_state(initial_points.shape[0])
        initial_data = self._evaluate(initial_points, eval_seeds)
        self.observed_data = self.observed_data + initial_data
        seed_everything(generate_seed(global_tell_init_key))
        seed = generate_seed(tell_init_key)
        self.agent.tell_initial_data(self._to_unit(self.observed_data), seed)

        # Log initial points info. For constrained problems, "best" means best
        # feasible (NaN until a feasible point is observed).
        best_label = (
            "best feasible observation" if self.constrained else "best observation"
        )
        initial_feasible = is_feasible(initial_data, self.constraint_specs)
        if self.logger is not None:
            message = f"Initial points evaluated: {self.n_initial_points}"
            if not self.multi_objective:
                initial_best = running_best_feasible(
                    initial_data.objectives[:, 0], initial_feasible
                )[-1]
                message += f"\nInitial {best_label}: {float(initial_best):.4f}"
            if self.constrained:
                message += (
                    "\nInitial feasible points: "
                    f"{int(initial_feasible.sum())}/{initial_data.n}"
                )
            self.logger.info(message)

        if self.wandb_run is not None:
            self._log_points_to_wandb(
                start=0,
                batch_index=0,
                feasible=initial_feasible,
            )

        # Run core BO loop. Uses a while loop rather than a fixed iteration count
        # because agents may return fewer points than requested (e.g. during
        # initialization phases).
        ask_times: list[float] = []
        tell_times: list[float] = []
        eval_times: list[float] = []
        batch_idx = 0
        while self.observed_data.n < self.n_total_evaluations:
            remaining = self.n_total_evaluations - self.observed_data.n
            n_ask = min(self.batch_size, remaining)

            # Each iteration gets its own branch so adding iterations can't
            # shift other iterations' seeds. Keys within the iteration are
            # spawned upfront so new per-iteration methods can be added by
            # increasing the spawn count.
            iter_key = loop_key.spawn(1)[0]
            ask_key, tell_key, global_ask_key, global_tell_key = iter_key.spawn(4)

            # Ask the agent for new points to evaluate.
            seed_everything(generate_seed(global_ask_key))
            seed = generate_seed(ask_key)
            start = time.perf_counter()
            new_points = self.agent.ask(n_ask, seed)
            ask_time = time.perf_counter() - start
            ask_times.append(ask_time)
            if new_points.shape[0] == 0:
                msg = (
                    f"Agent {type(self.agent).__name__} returned no points when "
                    f"asked for {n_ask} in BO loop iteration {batch_idx + 1}."
                )
                raise RuntimeError(msg)
            new_points = self._from_unit(new_points)

            # Evaluate the problem at the new points, using the seeds at the new
            # points' evaluation indices.
            eval_idx = self.observed_data.n
            eval_seeds = eval_key.generate_state(eval_idx + new_points.shape[0])[
                eval_idx:
            ]
            start = time.perf_counter()
            new_points_dataset = self._evaluate(new_points, eval_seeds)
            eval_time = time.perf_counter() - start
            eval_times.append(eval_time)

            # Update the observed data with the new points and observations.
            self.observed_data = self.observed_data + new_points_dataset

            # Provide the new observations to the agent.
            seed_everything(generate_seed(global_tell_key))
            seed = generate_seed(tell_key)
            start = time.perf_counter()
            self.agent.tell(self._to_unit(new_points_dataset), seed)
            tell_time = time.perf_counter() - start
            tell_times.append(tell_time)

            # Log iteration info (note, only logs info about the entire batch, not
            # individual points).
            actual_batch_size = new_points.shape[0]
            feasible = is_feasible(self.observed_data, self.constraint_specs)
            if self.logger is not None:
                message = (
                    f"BO loop iteration {batch_idx + 1}:\n"
                    f"  Total evaluations: {self.observed_data.n}\n"
                    f"  Ask time: {ask_time:.4f}s\n"
                    f"  Eval time: {eval_time:.4f}s\n"
                    f"  Tell time: {tell_time:.4f}s"
                )
                if not self.multi_objective:
                    best_feasible_obs_so_far = running_best_feasible(
                        self.observed_data.objectives[:, 0], feasible
                    )
                    best_before_batch = best_feasible_obs_so_far[-actual_batch_size - 1]
                    best_after_batch = best_feasible_obs_so_far[-1]
                    new_best_in_batch = bool(
                        not np.isnan(best_after_batch)
                        and (
                            np.isnan(best_before_batch)
                            or best_after_batch > best_before_batch
                        )
                    )
                    message += (
                        f"\n  {best_label.capitalize()}: {float(best_after_batch):.4f}"
                        f"\n  New {best_label} in current batch: {new_best_in_batch}"
                    )
                if self.constrained:
                    n_feasible_in_batch = int(feasible[-actual_batch_size:].sum())
                    message += (
                        "\n  Feasible points in batch: "
                        f"{n_feasible_in_batch}/{actual_batch_size}\n"
                        "  Feasible points so far: "
                        f"{int(feasible.sum())}/{self.observed_data.n}"
                    )
                self.logger.info(message)

            # Log detailed metrics to WandB for each point in the batch.
            if self.wandb_run is not None:
                self._log_points_to_wandb(
                    start=self.observed_data.n - actual_batch_size,
                    batch_index=batch_idx + 1,
                    feasible=feasible,
                    times={
                        "ask_time": ask_time,
                        "eval_time": eval_time,
                        "tell_time": tell_time,
                    },
                )

            batch_idx += 1

        return RunResult(
            observed_data=self.observed_data,
            ask_times=ask_times,
            tell_times=tell_times,
            eval_times=eval_times,
        )
