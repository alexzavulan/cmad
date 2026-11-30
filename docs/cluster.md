# Running on the cluster

The experiments ran on AAU's AI-LAB cluster: Slurm, one NVIDIA L4 GPU per job, and the NVIDIA PyTorch container `pytorch_26.08.sif` run with Singularity. The setup is in the [README](../README.md#setup).

## Category tiers

An experiment runs on the categories of its tier (`configs/tier/`):

| Tier | Categories |
|---|---|
| `core` | all 15 MVTec AD categories; every reported experiment |
| `dev` | bottle, screw and carpet, for development runs |
| `roi5` | the five categories AnomalyDINO's foreground mask is defined for, used only by the unreported `negbank_roi` check |

## Feature cache

`slurm/extract_core.sbatch` fills the cache for one backbone and a list of layers, on the `core` tier. Layers already cached are skipped.

Submit it from the repository root: its log goes to `logs/` there, which is not tracked.

```
sbatch --job-name=extract_s --time=03:00:00 slurm/extract_core.sbatch dinov2_vits14 "last_raw"
```

## Experiments

An experiment is submitted as a job array, one array task per category:

```
python -m cmad.sweep experiment=<name> launcher=slurm              # write the job files
sbatch $CMAD_DATA_ROOT/results/sweeps/<name>/array.sbatch          # submit them
```

**Job files.** `launcher=slurm` fills in `slurm/array.sbatch` and writes it with the task list to `$CMAD_DATA_ROOT/results/sweeps/<name>/`. It needs only PyYAML, so it can run on the front-end. Adding `submit=true` submits the array as well.

**Inside a task.** Each task runs its category's runs in turn, skipping those that have already finished, so a task killed by the time limit can be resubmitted and resumes.

## Outputs

Everything lives under `$CMAD_DATA_ROOT`:

| Path | Contents |
|---|---|
| `features/` | the feature cache |
| `results/runs/` | one JSON record per run |
| `results/sweeps/<name>/` | the job files of each experiment |
| `results/logs/` | the job logs of the experiments (`slurm/extract_core.sbatch` and `slurm/gate2_anomalydino.sbatch` write theirs to `logs/` in the repository) |

Copy `results/runs/` to the machine where `python -m cmad.report` builds the tables.
