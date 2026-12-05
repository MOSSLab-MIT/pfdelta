"""Evaluate the trained generalization runs and write results_mean_std.json.

For every (training setup, model, case) leaf in RUNS, the three seed runs are
loaded from `runs/`, evaluated on the feasible test sets (n / n-1 / n-2) of every
case they were validated on, and the mean/std over seeds is written to
results/generalization/results_mean_std.json, which notebooks/generalization_figures.ipynb
turns into the paper figures.
"""

import argparse
import copy
import json
import os
import statistics
import sys
from pathlib import Path

from torch.utils.data import ConcatDataset
from torch_geometric.loader.dataloader import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)  # saved run configs store paths relative to the repo root

from scripts.utils import load_config, load_trainer  # noqa: E402

MODELS = ["canos", "graphconv", "powerflownet"]
SINGLE_CASES = ["case14", "case30", "case57", "case118", "case500"]
MIXED_CASES = ["case14_30_118", "case30_57_118", "case30_57_500", "case57_118_500"]
SEEDS = (42, 43, 44)
GRID_TYPES = ["n", "n-1", "n-2"]

# leaf key -> run directory (relative to runs/) holding one "seed=<s>_..." run per seed
RUNS = {}
for loss in ["pbl", "mse"]:
    for model in MODELS:
        for case in SINGLE_CASES:
            RUNS[f"normal.{loss}.task31.{model}.{case}"] = f"gen_apr0826/{loss}/task31/{model}/{case}"
        for case in MIXED_CASES:
            RUNS[f"normal.{loss}.task34.{model}.{case}"] = f"gen_apr0826/{loss}/task34/{model}/{case}"
        RUNS[f"normal.{loss}.task32.{model}"] = f"gen_apr0826/{loss}/task32/{model}"
        RUNS[f"normal.{loss}.task33.{model}"] = f"gen_apr0826/{loss}/task33/{model}"
for model in MODELS:
    RUNS[f"contingency.task31.{model}.case118"] = f"gen_apr3026_ctgy_select/pbl/task31/{model}/case118"
    RUNS[f"contingency.task34.{model}.case30_57_118"] = f"gen_apr3026_ctgy_select/pbl/task34/{model}/case30_57_118"
    RUNS[f"perturb.task34.{model}.case30_57_118"] = f"gen_apr3026_perturb_best/pbl/task34/{model}/case30_57_118"
# single-case perturbation runs, at the best sigma of each model
RUNS["perturb.task31.canos.case118"] = "gen_apr3026_perturb_sweep/pbl/task31/canos/case118"  # sigma=0.10
RUNS["perturb.task31.graphconv.case118"] = "gen_apr3026_perturb_sweep/pbl/task31/graphconv/case118"  # sigma=0.01
RUNS["perturb.task31.powerflownet.case118"] = "gen_apr1126_perturb/pbl/task31/powerflownet/case118"  # sigma=0.03


def split_cases(case_name):
    """'case30_57_118' -> ['case30', 'case57', 'case118']; 'case30' -> ['case30']."""
    parts = case_name.split("_")
    return [parts[0]] + ["case" + p for p in parts[1:]]


def find_seed_runs(run_dir):
    """Return {seed: run path} for the finished runs (non-empty summary.json) in run_dir."""
    runs = {}
    for child in sorted(run_dir.iterdir()):
        for seed in SEEDS:
            if child.is_dir() and child.name.startswith(f"seed={seed}_"):
                summary = child / "summary.json"
                if summary.exists() and json.loads(summary.read_text()):
                    runs.setdefault(seed, child)
    return runs


def run_loader(trainer, loader, index):
    """Mean of every validation loss over the batches of one dataloader."""
    running = trainer.calc_one_val_error(loader, index)
    running = [float(v) / max(len(loader), 1) for v in running]
    return dict(zip(trainer.val_loss_names, running))


def evaluate_run(run_path, is_task34):
    """Evaluate one trained run. Returns {dataset label: {loss name: value}}."""
    config = load_config(str(run_path))
    train_spec = config["dataset"]["datasets"][0]

    # Replace the validation specs by feasible-only test specs (n / n-1 / n-2) for
    # every single case they cover. split="test" would also include the 600
    # near-infeasible samples, which we exclude.
    eval_specs = []  # (spec, case, grid_type)
    for spec in config["dataset"]["datasets"][1:]:
        for case in split_cases(spec["case_name"]):
            for grid_type in GRID_TYPES:
                test_spec = copy.deepcopy(spec)
                test_spec["case_name"] = case
                test_spec["task"] = 1.3
                test_spec["split"] = f"separate_{case}_test_feasible_{grid_type}"
                eval_specs.append((test_spec, case, grid_type))
    config["dataset"]["datasets"] = [train_spec] + [spec for spec, _, _ in eval_specs]
    config["optim"]["train_params"]["batch_size"] = 100
    config["optim"]["val_params"]["batch_size"] = 100
    trainer = load_trainer(config)

    results = {}
    loaders = trainer.dataloaders[1:]
    for index, ((_, case, grid_type), loader) in enumerate(zip(eval_specs, loaders), start=1):
        results[f"{case}_{grid_type}"] = run_loader(trainer, loader, index)

    # Mean over the three grid types of a case (equal sample counts, so this is the
    # sample-weighted mean).
    cases = list(dict.fromkeys(case for _, case, _ in eval_specs))
    for case in cases:
        results[f"{case}_combined"] = {
            name: sum(results[f"{case}_{g}"][name] for g in GRID_TYPES) / len(GRID_TYPES)
            for name in trainer.val_loss_names
        }

    # Task 3.4: also evaluate on the training cases pooled together, mirroring how
    # the task 3.4 training set is built.
    if is_task34:
        train_cases = split_cases(train_spec["case_name"])
        indices = [1 + i for i, (_, case, _) in enumerate(eval_specs) if case in train_cases]
        pooled = ConcatDataset([trainer.datasets[i] for i in indices])
        loader = DataLoader(pooled, batch_size=100, shuffle=False)
        label = f"{train_spec['case_name']}_combined_cases"
        results[label] = run_loader(trainer, loader, len(eval_specs))

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "runs")
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "results/generalization/results_mean_std.json"
    )
    parser.add_argument("--leaves", nargs="*", help="only evaluate these leaf keys (default: all)")
    args = parser.parse_args()

    leaves = args.leaves or list(RUNS)
    results = {}
    for leaf in leaves:
        per_seed = {}
        for seed, run_path in find_seed_runs(args.runs_dir / RUNS[leaf]).items():
            print(f"[{leaf}] seed={seed} -> {run_path.name}")
            try:
                per_seed[seed] = evaluate_run(run_path, is_task34="task34" in leaf)
            except Exception as e:  # keep going, one broken run should not stop the sweep
                print(f"  ERROR {leaf} seed={seed}: {e!r}")

        # mean / std over seeds
        values = {}  # label -> loss name -> [value per seed]
        for res in per_seed.values():
            for label, losses in res.items():
                for name, value in losses.items():
                    values.setdefault(label, {}).setdefault(name, []).append(value)
        results[leaf] = {
            label: {
                name: {
                    "mean": statistics.mean(vals),
                    "std": statistics.stdev(vals),
                    "n_seeds": len(vals),
                    "values": vals,
                }
                for name, vals in by_name.items()
            }
            for label, by_name in values.items()
        }

        # write after every leaf so a partial sweep is not lost
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2))
    print(f"Wrote {len(results)} leaves to {args.output}")


if __name__ == "__main__":
    main()
