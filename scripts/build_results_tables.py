r"""Build CSV tables from raw ``*_ys.npy`` results for Harvard Dataverse.

Reads ``{problem}/{agent}/seed_{SEED}_ys.npy`` files (nested ``batch_{N}``
directories are ignored) and writes ``results.csv`` (one row per evaluation),
``problems.csv`` (one row per problem) into ``--out-dir``. The dimensionality and
stochasticity of Bencher problems are read from the ``seed_{SEED}_config.json`` files
saved next to the results. Results from v1.0.0 lack these fields, so use this script at
tag ``v1.0.0`` for those.

Usage:
    # Build the dataset, keeping only the problems and agents of interest:
    uv run python scripts/build_results_tables.py build \
        --results-root results \
        --out-dir dataverse \
        --problems "rover,mopta08,lasso-dna,svm,mujoco-ant,mujoco-humanoid" \
        --agents "random,turbo,saasbo,bounce,vanilla_bo,linear_bo,ibnn_depth_3"

    # Merge results into an existing table. Rows for any new problems are
    # copied from the new problems table, so that the existing one still covers
    # every result.
    uv run python scripts/build_results_tables.py append \
        --existing dataverse/results.csv \
        --new new_results.csv \
        --out dataverse/results.csv \
        --problems-table dataverse/problems.csv \
        --new-problems-table new_problems.csv
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bo_arena.problems.metadata import (
    BENCHER_RUN_DEFAULTS,
    SYNTHETIC_PROBLEM_METADATA,
)

RUN_DEFAULTS = {**BENCHER_RUN_DEFAULTS, **SYNTHETIC_PROBLEM_METADATA}
SEED_FILE_RE = re.compile(r"^seed_(\d+)_ys\.npy$")

RUN_KEY = ["problem", "agent", "seed"]

# Stable column order + human-readable description for each output table.
RESULTS_COLUMNS: dict[str, str] = {
    "problem": "Problem name; joins to problems.csv.",
    "agent": "BO agent that produced the run",
    "seed": "Random seed identifying a single optimisation run.",
    "iteration": "0-based index of the function evaluation within the run.",
    "y": "Observed black-box value.",
}
PROBLEMS_COLUMNS: dict[str, str] = {
    "problem": "Problem name (primary key).",
    "input_dim": "Dimensionality of the problem input space.",
    "n_initial_points": "Initial design points evaluated before the BO loop.",
    "n_total_evaluations": "Total function evaluations in a run.",
    "stochastic": (
        "Whether the problem is stochastic, i.e. repeated evaluations at the "
        "same input can return different y values."
    ),
}


def _comma_separated_set(value: str) -> set[str]:
    """Parse a comma-separated CLI value into a set of non-empty tokens."""
    return {token.strip() for token in value.split(",") if token.strip()}


def _find_run_files(
    results_root: Path,
    *,
    problems: set[str] | None = None,
    agents: set[str] | None = None,
) -> list[tuple[str, str, int, Path]]:
    """Find the results files directly inside ``{problem}/{agent}/``.

    Args:
        results_root: Directory containing
            ``{problem}/{agent}/seed_{SEED}_ys.npy`` files.
        problems: If given, keep only these problems.
        agents: If given, keep only these agents.

    Returns:
        A list of ``(problem, agent, seed, path)`` tuples, sorted by path.
    """
    runs: list[tuple[str, str, int, Path]] = []
    for path in sorted(results_root.glob("*/*/seed_*_ys.npy")):
        match = SEED_FILE_RE.match(path.name)
        if match is None:
            continue
        problem, agent = path.relative_to(results_root).parts[:2]
        if problems is not None and problem not in problems:
            continue
        if agents is not None and agent not in agents:
            continue
        runs.append((problem, agent, int(match.group(1)), path))
    return runs


def results_tree_to_dataframe(
    results_root: Path,
    *,
    problems: set[str] | None = None,
    agents: set[str] | None = None,
) -> pd.DataFrame:
    """Walk a results tree and return the tidy long-format results table.

    Only files directly inside ``{problem}/{agent}/`` are read.

    Args:
        results_root: Directory containing
            ``{problem}/{agent}/seed_{SEED}_ys.npy`` files.
        problems: If given, keep only these problems.
        agents: If given, keep only these agents.

    Returns:
        A DataFrame with the columns of :data:`RESULTS_COLUMNS`.

    Raises:
        FileNotFoundError: If there are no matching results files.
        ValueError: If any results do not have shape (n_evals, 1), e.g. because they
            are for a multi-objective problem.
    """
    frames: list[pd.DataFrame] = []
    for problem, agent, seed, path in _find_run_files(
        results_root, problems=problems, agents=agents
    ):
        ys = np.load(path).astype(np.float64)
        if ys.ndim != 2 or ys.shape[1] != 1:
            msg = (
                f"{path} has shape {ys.shape}, but only single-objective results with "
                "shape (n_evals, 1) are supported. For results generated with v1.0.0, "
                "use this script at tag v1.0.0."
            )
            raise ValueError(msg)
        frames.append(
            pd.DataFrame({
                "problem": problem,
                "agent": agent,
                "seed": np.int64(seed),
                "iteration": np.arange(ys.shape[0], dtype=np.int32),
                "y": ys[:, 0],
            })
        )
    if not frames:
        msg = (
            f"No matching '{{problem}}/{{agent}}/seed_*_ys.npy' files found "
            f"under {results_root}"
        )
        raise FileNotFoundError(msg)
    return pd.concat(frames, ignore_index=True)[list(RESULTS_COLUMNS)]


def _read_problem_properties(config_paths: list[Path]) -> tuple[int, bool]:
    """Read a Bencher problem's dimensionality and stochasticity from its run configs.

    Args:
        config_paths: Config files of all runs on the problem.

    Returns:
        The input dimensionality, and whether the problem is stochastic.

    Raises:
        ValueError: If a config lacks these fields, or if the runs disagree (e.g.
            because they used different versions of Bencher).
    """
    properties: dict[tuple[int, bool], Path] = {}
    for path in config_paths:
        config = json.loads(path.read_text(encoding="utf-8"))
        if "input_dim" not in config or "stochastic" not in config:
            msg = (
                f"{path} has no 'input_dim' or 'stochastic' field. For results "
                "generated with v1.0.0, use this script at tag v1.0.0."
            )
            raise ValueError(msg)
        key = (int(config["input_dim"]), bool(config["stochastic"]))
        properties.setdefault(key, path)
    if len(properties) != 1:
        details = "\n".join(
            f"input_dim={dim}, stochastic={stochastic}: e.g. {path}"
            for (dim, stochastic), path in properties.items()
        )
        msg = f"Runs on the same problem have different properties:\n{details}"
        raise ValueError(msg)
    return next(iter(properties))


def problems_to_dataframe(
    results_root: Path,
    *,
    problems: set[str] | None = None,
    agents: set[str] | None = None,
) -> pd.DataFrame:
    """Build the per-problem metadata table for the problems in a results tree.

    Args:
        results_root: Directory containing
            ``{problem}/{agent}/seed_{SEED}_ys.npy`` files.
        problems: If given, keep only these problems.
        agents: If given, keep only these agents.

    Returns:
        A DataFrame with the columns of :data:`PROBLEMS_COLUMNS`.

    Raises:
        ValueError: If any problem has no registered run defaults.
    """
    config_paths: dict[str, list[Path]] = {}
    for problem, _, seed, path in _find_run_files(
        results_root, problems=problems, agents=agents
    ):
        config_paths.setdefault(problem, []).append(
            path.with_name(f"seed_{seed}_config.json")
        )
    unknown = sorted(config_paths.keys() - RUN_DEFAULTS.keys())
    if unknown:
        msg = (
            f"No run defaults registered for: {', '.join(unknown)}. Register "
            "them in bo_arena/problems/metadata.py."
        )
        raise ValueError(msg)
    rows: list[dict[str, Any]] = []
    for problem in sorted(config_paths):
        if problem in SYNTHETIC_PROBLEM_METADATA:
            metadata = SYNTHETIC_PROBLEM_METADATA[problem]
            input_dim, stochastic = metadata.input_dim, metadata.stochastic
        else:
            input_dim, stochastic = _read_problem_properties(config_paths[problem])
        rows.append({
            "problem": problem,
            "input_dim": input_dim,
            "n_initial_points": RUN_DEFAULTS[problem].default_n_initial_points,
            "n_total_evaluations": RUN_DEFAULTS[problem].default_n_total_evaluations,
            "stochastic": stochastic,
        })
    return pd.DataFrame(rows, columns=list(PROBLEMS_COLUMNS))


def _read_problems_table(path: Path) -> pd.DataFrame:
    """Read a problems table, checking its schema."""
    problems_df = pd.read_csv(path)
    if list(problems_df.columns) != list(PROBLEMS_COLUMNS):
        msg = f"{path} does not match the expected problems schema."
        raise ValueError(msg)
    return problems_df


def append_results(
    existing: Path,
    new: Path,
    out: Path,
    problems_table: Path,
    new_problems_table: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Concatenate a new results table onto an existing one, checking keys.

    The problems table at ``problems_table`` is updated in place with rows from
    ``new_problems_table`` for any problems in the merged results that it does not
    already cover; existing rows are left untouched. Nothing is written if any check
    fails.

    Returns:
        The merged results table and the updated problems table.

    Raises:
        ValueError: If the schemas differ, the two tables share any run
            (a ``(problem, agent, seed)`` tuple) or a new problem has no row in
            ``new_problems_table``.
    """
    existing_df = pd.read_csv(existing)
    new_df = pd.read_csv(new)
    for label, frame in ((existing, existing_df), (new, new_df)):
        if list(frame.columns) != list(RESULTS_COLUMNS):
            msg = f"{label} does not match the expected results schema."
            raise ValueError(msg)
    overlap = (
        existing_df[RUN_KEY]
        .drop_duplicates()
        .merge(new_df[RUN_KEY].drop_duplicates(), on=RUN_KEY, how="inner")
    )
    if not overlap.empty:
        msg = (
            f"{len(overlap)} run(s) appear in both tables; refusing to create "
            f"duplicates. First few:\n{overlap.head().to_string(index=False)}"
        )
        raise ValueError(msg)
    merged = pd.concat([existing_df, new_df], ignore_index=True)

    problems_df = _read_problems_table(problems_table)
    missing = set(merged["problem"]) - set(problems_df["problem"])
    if missing:
        if new_problems_table is None:
            msg = (
                f"{problems_table} has no rows for: {', '.join(sorted(missing))}. "
                "Pass --new-problems-table with the problems.csv that was built "
                "alongside the new results."
            )
            raise ValueError(msg)
        new_problems_df = _read_problems_table(new_problems_table)
        uncovered = sorted(missing - set(new_problems_df["problem"]))
        if uncovered:
            msg = f"{new_problems_table} has no rows for: {', '.join(uncovered)}."
            raise ValueError(msg)
        new_rows = new_problems_df[new_problems_df["problem"].isin(missing)]
        problems_df = pd.concat([problems_df, new_rows], ignore_index=True).sort_values(
            "problem", ignore_index=True
        )

    merged.to_csv(out, index=False)
    problems_df.to_csv(problems_table, index=False)
    return merged, problems_df


def _cmd_build(args: argparse.Namespace) -> None:
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    results_df = results_tree_to_dataframe(
        args.results_root,
        problems=args.problems,
        agents=args.agents,
    )
    problems_df = problems_to_dataframe(
        args.results_root,
        problems=args.problems,
        agents=args.agents,
    )

    results_df.to_csv(out_dir / "results.csv", index=False)
    problems_df.to_csv(out_dir / "problems.csv", index=False)

    n_runs = results_df.groupby(RUN_KEY).ngroups
    print(f"Wrote {out_dir / 'results.csv'} ({len(results_df):,} rows, {n_runs} runs)")
    print(f"Wrote {out_dir / 'problems.csv'} ({len(problems_df)} problems)")


def _cmd_append(args: argparse.Namespace) -> None:
    merged, problems_df = append_results(
        args.existing,
        args.new,
        args.out,
        args.problems_table,
        args.new_problems_table,
    )
    print(f"Wrote {args.out} ({len(merged):,} rows)")
    print(f"Wrote {args.problems_table} ({len(problems_df)} problems)")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="Build CSV tables from a results tree.")
    build.add_argument("--results-root", type=Path, required=True)
    build.add_argument("--out-dir", type=Path, required=True)
    build.add_argument(
        "--problems",
        type=_comma_separated_set,
        default=None,
        help="Comma-separated problems to keep (default: all found in the tree).",
    )
    build.add_argument(
        "--agents",
        type=_comma_separated_set,
        default=None,
        help="Comma-separated agents to keep (default: all found in the tree).",
    )
    build.set_defaults(func=_cmd_build)

    append = sub.add_parser("append", help="Append a new results table onto another.")
    append.add_argument("--existing", type=Path, required=True)
    append.add_argument("--new", type=Path, required=True)
    append.add_argument("--out", type=Path, required=True)
    append.add_argument(
        "--problems-table",
        type=Path,
        required=True,
        help="problems.csv to update in place with rows for any new problems.",
    )
    append.add_argument(
        "--new-problems-table",
        type=Path,
        default=None,
        help="problems.csv built alongside --new. Required if it has new problems.",
    )
    append.set_defaults(func=_cmd_append)

    return parser


def main() -> None:
    """Entry point."""
    args = _build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
