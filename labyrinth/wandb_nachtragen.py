"""Create wandb runs (offline) for finished runs afterwards, from verlauf.csv + config.
Only runs without their own wandb folder (trained before 11.12.). Upload afterwards with:
    wandb login   (once)
    wandb sync laeufe/v6/*/wandb/offline-run-*

python wandb_nachtragen.py [laeufe/v6] [--project latent-reasoning-labyrinth]
"""
import argparse
import csv
import glob
import os
import time

import yaml

os.environ.setdefault("WANDB_MODE", "offline")
import wandb  # noqa: E402


def find_config(name):
    matches = glob.glob(f"configs/**/{name}.yaml", recursive=True)
    return yaml.safe_load(open(matches[0])) if matches else {"name": name}


def numeric_values(row):
    """All columns of a CSV row that are numbers, as val/<column>."""
    values = {}
    for key, value in row.items():
        try:
            values[f"val/{key}"] = float(value)
        except (TypeError, ValueError):
            pass
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ordner", nargs="?", default="laeufe/v6")
    parser.add_argument("--project", default="latent-reasoning-labyrinth")
    args = parser.parse_args()

    for csv_path in sorted(glob.glob(os.path.join(args.ordner, "*", "verlauf.csv"))):
        run_dir = os.path.dirname(csv_path)
        name = os.path.basename(run_dir)

        if os.path.isdir(os.path.join(run_dir, "wandb")):
            print("übersprungen (hat schon wandb):", name)
            continue
        if time.time() - os.path.getmtime(csv_path) < 30 * 60:      # probably still running
            print("übersprungen (läuft noch?):", name)
            continue

        run = wandb.init(project=args.project, name=name, id=name, config=find_config(name), dir=run_dir,
                         tags=["nachgetragen"], notes="aus verlauf.csv nachgetragen (nur Validierung)")

        for row in csv.DictReader(open(csv_path)):
            step = int(float(row.pop("schritt")))
            run.log(numeric_values(row), step=step)

        # Attach the extra evaluations as tables (perturbation, probe, generalization)
        for extra in ("stoerung.csv", "probe.csv", "verallgemeinerung.csv"):
            path = os.path.join(run_dir, extra)
            if os.path.exists(path):
                rows = list(csv.reader(open(path)))
                if len(rows) > 1:
                    run.log({extra[:-4]: wandb.Table(columns=rows[0], data=rows[1:])})

        run.finish()
        print("angelegt:", name)
