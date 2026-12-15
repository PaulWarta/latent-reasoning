"""Example mazes for slides 2, 24 and 35 (English labels).

python plot_labyrinth.py [--seed 3]
  → bilder/maze_question_en.png  (slide 2/35: start S, two targets A and B, no solution)
  → bilder/maze_task_en.png      (slide 24: input | training target = cells reachable from the start)
"""
import argparse
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from heatmap_raster import draw_walls  # noqa: E402
from raster import load  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
IMAGES = os.path.join(HERE, "bilder")
N = 8
BLUE, GREEN_AREA, TEXT = "#257de0", "#bfe8d9", "#191919"


def frame_axes(ax):
    ax.set_xlim(-.1, N + .1)
    ax.set_ylim(N + .1, -.1)
    ax.set_aspect("equal")
    ax.axis("off")


def letter(ax, cell, text, color, size=26):
    row, col = divmod(int(cell), N)
    ax.text(col + .5, row + .5, text, ha="center", va="center", fontsize=size, color=color, weight="bold")


def thick_walls(ax, walls):
    draw_walls(ax, walls, N)
    for line in ax.lines:
        line.set_linewidth(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()

    val = load(N, 2000, 1, 10, seed=123456)

    # Long paths and targets not right next to the start (otherwise the question to the audience is trivial)
    start_row, start_col = np.divmod(val["start"], N)
    target_row, target_col = np.divmod(val["target"], N)
    manhattan = np.abs(start_row - target_row) + np.abs(start_col - target_col)
    candidates = np.nonzero((val["cell_dist"].max(1) >= 16) & (val["target_dist"] >= 10) & (manhattan >= 4))[0]
    i = np.random.default_rng(args.seed).choice(candidates)

    walls, start, target, decoy = val["walls"][i], val["start"][i], val["target"][i], val["decoy"][i]
    reachable = (val["cell_dist"][i] >= 0).reshape(N, N)

    # Slide 2/35: question to the audience. Random order of the targets, so that A is not always the reachable one.
    fig, ax = plt.subplots(figsize=(6, 6))
    thick_walls(ax, walls)
    letter(ax, start, "S", BLUE)
    cell_a, cell_b = (target, decoy) if args.seed % 2 else (decoy, target)
    letter(ax, cell_a, "A", "#f47230")
    letter(ax, cell_b, "B", "#f47230")
    frame_axes(ax)
    fig.savefig(os.path.join(IMAGES, "maze_question_en.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"reachable from S: {'A' if cell_a == target else 'B'}")

    # Slide 24: input and training target
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.4))
    for ax, title, show_area in ((axes[0], "Input: walls + start", False),
                                 (axes[1], "Training target: reachable from S?", True)):
        if show_area:
            ax.imshow(np.where(reachable, 1.0, 0.0), cmap=matplotlib.colors.ListedColormap(["white", GREEN_AREA]),
                      vmin=0, vmax=1, extent=(0, N, N, 0))
        thick_walls(ax, walls)
        letter(ax, start, "S", BLUE)
        frame_axes(ax)
        ax.set_title(title, fontsize=17, color=TEXT, pad=12)

    fig.text(0.5, 0.03, "one label per cell, only at the end – never a path, never an intermediate step",
             ha="center", fontsize=14, color="#666666")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.1, wspace=0.08)
    fig.savefig(os.path.join(IMAGES, "maze_task_en.png"), dpi=200)
    plt.close(fig)
    print("-> bilder/maze_question_en.png, bilder/maze_task_en.png")


if __name__ == "__main__":
    main()
