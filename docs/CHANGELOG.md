# Changelog

## v2.0.0 (unreleased)

- `BencherProblem` now fetches a problem's metadata (dimensionality, whether it is stochastic) from the `bencher` server when it is created, so the server must already be running and its image must be built with `bencherscaffold>=0.7.0`. Default numbers of initial points and total evaluations are still set in `bo-arena`, in `BENCHER_RUN_DEFAULTS` (which replaces `PROBLEM_METADATA`).
- Any continuous `bencher` problem with a fixed dimensionality can now be run by name. Problems without an entry in `BENCHER_RUN_DEFAULTS` need the number of initial points and total evaluations to be specified for each run.
- The entries for the six `bbob-*` problems have been removed, as `bencher` does not define a dimensionality for them.
- The newer `bencher` image also changes the objectives of `rover` and `lunarlander` (see [bencher#18](https://github.com/lpapenme/bencher/pull/18)), so results on these problems are not comparable with those from v1.0.0.
- Agents are now constructed with the problem's metadata, e.g. `VanillaBO(problem_metadata=problem.metadata)`, rather than with `input_dim`.
- Added support for black-box constraints. Problems define them in `ProblemMetadata.constraints` (read from the server for `bencher` problems) and return their values in `Dataset.constraints`. Constrained problems can only be run with agents that set `supports_constraints = True`, which is currently only `Random`.
- Added support for multi-objective problems. Problems define their objectives in `ProblemMetadata.objectives` (read from the server for `bencher` problems), which also sets the column order of `Dataset.objectives` and the hypervolume reference point. Multi-objective problems can only be run with agents that set `supports_multi_objective = True`.
- `scripts/experiment_runner.py` now saves `ys.npy` files with shape `(n_evals, n_objectives)`, rather than `(n_evals,)`, including for single-objective problems.
- `scripts/build_results_tables.py` now reads problem properties from the config saved with each run. Use the script at tag `v1.0.0` for v1.0.0 results.

## v1.0.0

Initial release of codebase to accompany the paper, run with the codebase at tag `v1.0.0`.

For running the experiments, we used the following Docker images available on Docker Hub:
- `bo-arena`: `docker://tchristie/bo-arena@sha256:e1eb20f52187709dd3f325e103cf48805fd48b18449366c91d112bdf02a403a1`
- `bencher`: `docker://tchristie/bencher@sha256:a7ca83f6d0b3810ed8dc03bb210aa35c46e65d5d19e4371aa7dbf038be3b6467`

These were used to create Singularity `.sif` files using the commands `bash slurm/submit.sh pull_bencher_singularity.sbatch` and `bash slurm/submit.sh pull_bo_arena_singularity.sbatch`. The exact `.sif` files used for running the experiments can be found [here](https://drive.google.com/drive/folders/1HCIabVFaGDb_4sDIJ_mUK9PBOEQKXhTC?usp=sharing).

### Experiment Commands

Below are the commands used to run the experiments for the leaderboard:

```
python slurm/submit.py \
--problem rover,mopta08,lasso-dna,svm,mujoco-ant,mujoco-humanoid \
--agent vanilla_bo,linear_bo,random,turbo,ibnn \
--seed-range 0-19
```

The bounce results are obtained via the following command (as the number of initial points used in the paper is 5, due to a low-dimensional subspace being used at the start):

```
python slurm/submit.py \
--problem rover,mopta08,lasso-dna,svm,mujoco-ant,mujoco-humanoid \
--agent bounce \
--n-init 5 \
--seed-range 0-19
```

The SAASBO results are obtained via the following command, as we limited the total number of evaluations to 500 due to the expense of running the algorithm (and didn't run on mujoco-humanoid as it was too expensive to run with SAASBO):

```
python slurm/submit.py \
--problem rover,mopta08,lasso-dna,svm,mujoco-ant \
--agent saasbo \
--n-evals 500 \
--seed-range 0-19
```

Code used for plotting the leaderboard figure can be found in `notebooks/plotting.py`.
