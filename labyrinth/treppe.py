"""
v6: What does the model know after every thought? Reads out the reachable set at Q and after every thought
(score = h . F[cell]) and evaluates per distance group. A "staircase" (farther cells become correct with
every thought) would be evidence for a repeated search step.

  python treppe.py laeufe/v6/r8_coconut_any_v6/letzter.pt [--C 8] [--anzahl 2000]
Writes treppe.csv into the run folder.
"""
import argparse
import csv
import os

from modell_raster import load_grid_model
from train import get_device
from train_raster import directedness, load_like_training, metrics, predict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt")
    parser.add_argument("--C", type=int, default=None, help="Anzahl Gedanken (Standard: aus dem Checkpoint)")
    parser.add_argument("--anzahl", dest="count", type=int, default=2000)
    args = parser.parse_args()

    device = get_device()
    model, ckpt, cfg = load_grid_model(args.ckpt)
    model.to(device)
    C = args.C if args.C is not None else ckpt.get("gedanken", 0)

    val = load_like_training(cfg, args.count)
    logits = predict(model, val, cfg["n"], cfg["modus"], C, device, targets=cfg.get("ziele", False))

    rows = []
    for k in range(logits.shape[1]):
        result = {**metrics(logits[:, k], val), **directedness(logits[:, k], val, cfg["n"])}
        name = "Q" if k == 0 else f"G{k}"
        print(f"{name:>3}  " + " ".join(f"{x}:{v:.2f}" for x, v in result.items()))
        rows.append({"position": name, **result})

    path = os.path.join(os.path.dirname(args.ckpt), "treppe.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("->", path)


if __name__ == "__main__":
    main()
