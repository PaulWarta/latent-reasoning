"""Fertige Läufe nachträglich als wandb-Runs anlegen (offline), aus verlauf.csv + Config.
Nur Läufe ohne eigenen wandb-Ordner (vor dem 11.12. trainiert). Danach hochladen mit:
    wandb login   (einmalig)
    wandb sync laeufe/v6/*/wandb/offline-run-*
python wandb_nachtragen.py [laeufe/v6] [--project latent-reasoning-labyrinth]"""
import argparse
import csv
import glob
import os

import yaml

os.environ.setdefault("WANDB_MODE", "offline")
import wandb


def finde_config(name):
    treffer = glob.glob(f"configs/**/{name}.yaml", recursive=True)
    return yaml.safe_load(open(treffer[0])) if treffer else {"name": name}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("ordner", nargs="?", default="laeufe/v6")
    p.add_argument("--project", default="latent-reasoning-labyrinth")
    a = p.parse_args()
    for csv_pfad in sorted(glob.glob(os.path.join(a.ordner, "*", "verlauf.csv"))):
        lauf = os.path.dirname(csv_pfad)
        name = os.path.basename(lauf)
        if os.path.isdir(os.path.join(lauf, "wandb")):
            print("übersprungen (hat schon wandb):", name)
            continue
        import time
        if time.time() - os.path.getmtime(csv_pfad) < 30 * 60:      # läuft vermutlich gerade
            print("übersprungen (läuft noch?):", name)
            continue
        cfg = finde_config(name)
        run = wandb.init(project=a.project, name=name, id=name, config=cfg, dir=lauf,
                         tags=["nachgetragen"], notes="aus verlauf.csv nachgetragen (nur Validierung)")
        for z in csv.DictReader(open(csv_pfad)):
            schritt = int(float(z.pop("schritt")))
            werte = {}
            for k, v in z.items():
                try:
                    werte[f"val/{k}"] = float(v)
                except (TypeError, ValueError):
                    pass
            run.log(werte, step=schritt)
        # Zusatz-Auswertungen als Tabellen anhängen (Störung, Probe, Verallgemeinerung)
        for extra in ("stoerung.csv", "probe.csv", "verallgemeinerung.csv"):
            pfad = os.path.join(lauf, extra)
            if os.path.exists(pfad):
                zeilen = list(csv.reader(open(pfad)))
                if len(zeilen) > 1:
                    run.log({extra[:-4]: wandb.Table(columns=zeilen[0], data=zeilen[1:])})
        run.finish()
        print("angelegt:", name)
