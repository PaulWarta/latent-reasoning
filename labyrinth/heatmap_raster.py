"""
v6 heatmap: what does the model consider reachable at Q and after every thought?
Readout as in training: Score(cell) = h . F[cell] + b, shown as probability sigmoid(score).

One row per example: on the left the maze (walls, S, Z, X, true reachable set in green, number = BFS distance),
then one map per position (Q, G1, ..., GC). Red box = wrong prediction.

  python heatmap_raster.py laeufe/v6/r8_coconut_any_v6/letzter.pt [--anzahl 4] [--C 8] [--seed 0] [--min_e 10] [--auswahl verbessert]
--auswahl verbessert: only examples where the thoughts correct >= 6 cells (otherwise random).
--min_e: only examples whose reachable region extends at least this far (more interesting: long paths).
Writes heatmap.png into the run folder.
"""
import argparse
import os

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from modell_raster import load_grid_model  # noqa: E402
from raster import DIRECTIONS  # noqa: E402
from train import get_device  # noqa: E402
from train_raster import load_like_training, predict  # noqa: E402


def draw_walls(ax, walls, n):
    """Closed sides as black lines. Every inner wall is drawn once (right and bottom side of a cell)."""
    for cell in range(n * n):
        row, col = divmod(cell, n)
        for bit, direction in enumerate(DIRECTIONS):
            if walls[cell] >> bit & 1:
                continue                     # open
            if direction == (0, 1):
                ax.plot([col + 1, col + 1], [row, row + 1], "k", lw=1.5)
            elif direction == (1, 0):
                ax.plot([col, col + 1], [row + 1, row + 1], "k", lw=1.5)
            elif direction == (-1, 0) and row == 0:
                ax.plot([col, col + 1], [0, 0], "k", lw=1.5)
            elif direction == (0, -1) and col == 0:
                ax.plot([0, 0], [row, row + 1], "k", lw=1.5)


def mark_cells(ax, data, i, n, english):
    for name, cell, color in [("S", data["start"][i], "blue"), ("T" if english else "Z", data["target"][i], "green"),
                              ("X", data["decoy"][i], "red")]:
        row, col = divmod(int(cell), n)
        ax.text(col + .5, row + .5, name, ha="center", va="center", fontsize=10, color=color, weight="bold")


def frame_axes(ax, n, title):
    ax.set_xlim(-.05, n + .05)
    ax.set_ylim(n + .05, -.05)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=9)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt")
    parser.add_argument("--anzahl", dest="count", type=int, default=4)
    parser.add_argument("--C", type=int, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min_e", dest="min_extent", type=int, default=10)
    parser.add_argument("--auswahl", dest="selection", choices=["zufall", "verbessert"], default="zufall")
    parser.add_argument("--out", default=None)
    parser.add_argument("--en", dest="english", action="store_true",
                        help="englische Beschriftung, ohne Laufnamen (für Folien)")
    args = parser.parse_args()
    english = args.english

    device = get_device()
    model, ckpt, cfg = load_grid_model(args.ckpt)
    model.to(device)
    n, C = cfg["n"], (args.C if args.C is not None else ckpt.get("gedanken", 0))

    # Predictions and errors per maze at every position
    val = load_like_training(cfg, 2000)
    logits = predict(model, val, n, cfg["modus"], C, device, targets=cfg.get("ziele", False))   # (2000, C+1, n*n)
    errors = ((logits > 0) != torch.from_numpy(val["cell_dist"] >= 0)[:, None]).sum(2).numpy()
    print("Fehler pro Labyrinth (Mittel) an Q, G1, ...:", errors.mean(0).round(2))

    # Choose the examples
    eligible = val["cell_dist"].max(1) >= args.min_extent
    if args.selection == "verbessert":           # thoughts correct a lot: >= 6 cells fewer wrong than at Q
        eligible &= errors[:, 0] - errors[:, -1] >= 6
    candidates = np.nonzero(eligible)[0]
    print(f"{len(candidates)} Kandidaten ({args.selection})")
    chosen = np.random.default_rng(args.seed).choice(candidates, args.count, replace=False)
    examples = {k: v[chosen] for k, v in val.items()}
    prob = torch.sigmoid(logits[chosen]).numpy()                              # (count, C+1, n*n)
    K = prob.shape[1]

    # Draw: column 0 = maze with the true set, then one map per position
    fig, axes = plt.subplots(args.count, K + 1, figsize=(1.9 * (K + 1), 2.0 * args.count), squeeze=False)
    for r in range(args.count):
        dist = examples["cell_dist"][r]
        reachable = (dist >= 0).reshape(n, n)

        ax = axes[r, 0]
        ax.imshow(reachable, cmap="Greens", vmin=0, vmax=2.5, extent=(0, n, n, 0))
        for cell in range(n * n):
            if dist[cell] > 0:
                ax.text(cell % n + .5, cell // n + .8, str(dist[cell]), ha="center", fontsize=5, color="gray")
        draw_walls(ax, examples["walls"][r], n)
        mark_cells(ax, examples, r, n, english)
        frame_axes(ax, n, f"Maze (max. distance {dist.max()})" if english else f"Labyrinth (max. Entf. {dist.max()})")

        for k in range(K):
            ax = axes[r, k + 1]
            p_k = prob[r, k].reshape(n, n)
            ax.imshow(p_k, cmap="viridis", vmin=0, vmax=1, extent=(0, n, n, 0))

            wrong = (p_k > 0.5) != reachable
            for row, col in zip(*np.nonzero(wrong)):
                ax.add_patch(plt.Rectangle((col + .05, row + .05), .9, .9, fill=False, ec="red", lw=1))

            draw_walls(ax, examples["walls"][r], n)
            mark_cells(ax, examples, r, n, english)
            if english:
                frame_axes(ax, n, ("Before thoughts" if k == 0 else f"Thought {k}") + f"  ({int(wrong.sum())} wrong)")
            else:
                frame_axes(ax, n, ("Q" if k == 0 else f"Gedanke {k}") + f"  ({int(wrong.sum())} falsch)")

    if english:
        fig.suptitle("P(reachable) read out after each step  (yellow = 1, purple = 0, red box = wrong;  "
                     "S = start, T = target, X = decoy)", fontsize=10)
    else:
        fig.suptitle(f"{cfg['name']}: P(erreichbar) nach jeder Position (gelb = 1, lila = 0, rot = falsch)", fontsize=10)
    fig.tight_layout()

    out = args.out or os.path.join(os.path.dirname(args.ckpt), "heatmap.png")
    fig.savefig(out, dpi=200 if english else 110)
    print("->", out)


if __name__ == "__main__":
    main()
