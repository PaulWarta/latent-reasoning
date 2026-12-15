"""
What do the thoughts "think" (edge-list versions v2-v5)? For every thought h_i: dot product with every symbol
embedding E[c]. Because input and output embeddings are shared, <h_i, E[c]> is the logit the thought gives symbol c.
From data v4 on the cells have random names per maze; perm[cell] = symbol maps them back onto the grid.

  1. Image: heatmap of every thought over the maze (softmax over the n*n cells) for several examples
  2. Groups (as in Zhu et al. Tab. 5), mean dot product per thought i (compared with distance i):
       erreicht     = distance <= i (without target)               ("reached")
       Front        = distance == i (without target)               ("frontier")
       Weg          = cell on the path to the target after i steps ("path")
       später       = reachable, but farther than i                ("later")
       unerreichbar = other region (without decoy)                 ("unreachable")
       Ziel / Gegen-Ziel = the two cells from the question (they are in the prompt, so kept separate)

Usage (from labyrinth/):
    python heatmap.py laeufe/coconut_v4_s0/letzter.pt --d 4 --gruppen 1000
"""
import argparse
import json

import numpy as np
import torch

from daten import cache_name, prefix_length
from generator import cell_id, cell_position
from modell import build_model, forward_pass

GROUPS = ["erreicht", "Front", "Weg", "später", "unerreichbar", "Ziel", "Gegen-Ziel"]


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    largest_n = max(cfg["groessen"]) if "groessen" in cfg else cfg["n"]
    n_positions = cfg.get("n_positions",
                          prefix_length(largest_n, cfg.get("daten_version", 3)) + cfg["gedanken"] + 8)
    model = build_model(cfg["n_layer"], cfg["n_head"], cfg["n_embd"], n_positions=n_positions)
    model.load_state_dict(ckpt["model"])
    cfg = dict(cfg, gedanken=ckpt.get("gedanken", cfg["gedanken"]))   # thought curriculum: C of the last stage
    return model.to(device).eval(), cfg, ckpt["schritt"]


def load_val(cfg, n=None):
    if "groessen" in cfg:
        n = n or max(cfg["groessen"])
        d_test_max = cfg["groessen"][n]["d_test_max"]
    else:
        n, d_test_max = cfg["n"], cfg["d_test_max"]
    version = cfg.get("daten_version", 3 if "groessen" in cfg else 2)

    name = "data/" + cache_name(n, cfg["val_anzahl"], 1, d_test_max, 123456, version)
    cached = np.load(name + ".npz")
    val = {k: cached[k] for k in cached.files}
    examples = json.load(open(name + ".json"))

    if "perm" not in val:
        val["perm"] = np.tile(np.arange(64), (len(examples), 1))
    for example, perm in zip(examples, val["perm"]):
        example.setdefault("perm", [int(x) for x in perm])
    return val, examples


@torch.no_grad()
def thought_scores(model, ids, cfg, device):
    """-> scores (B, C, 64) = <h_i, E[symbol]>, logits of the answer (B, VOCAB)"""
    ids = torch.from_numpy(ids.astype(np.int64)).to(device)
    logits, thoughts = forward_pass(model, ids, "coconut", cfg["gedanken"],
                                    with_answer_token=cfg.get("antwort_token", True))
    E = model.transformer.wte.weight[:64]
    return (thoughts @ E.T).float().cpu().numpy(), logits.float().cpu().numpy()


def distances(example):
    return {cell: int(k) for k, cells in example["reachable_k"].items() for cell in cells}


def draw_walls(ax, example):
    n = example["n"]
    open_passages = {tuple(sorted(e)) for e in example["edges"]}
    for row in range(n):
        for col in range(n):
            cell = cell_id(row, col)
            if col + 1 < n and tuple(sorted((cell, cell_id(row, col + 1)))) not in open_passages:
                ax.plot([col + .5, col + .5], [row - .5, row + .5], "w", lw=2.5)
            if row + 1 < n and tuple(sorted((cell, cell_id(row + 1, col)))) not in open_passages:
                ax.plot([col - .5, col + .5], [row + .5, row + .5], "w", lw=2.5)


def is_correct(answer_logits, example):
    perm = example["perm"]
    return answer_logits[perm[example["target"]]] > answer_logits[perm[example["neg_target"]]]


def draw_image(examples, cfg, step, path):
    """examples = [(scores (C, 64), answer logits, example), ...] -> one row per example"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C = cfg["gedanken"]
    fig, axs = plt.subplots(len(examples), C, figsize=(2.2 * C, 2.4 * len(examples)), squeeze=False)
    for r, (scores, logits, example) in enumerate(examples):
        n, perm = example["n"], example["perm"]
        cells = [cell_id(row, col) for row in range(n) for col in range(n)]
        dist = distances(example)

        for i in range(C):
            ax = axs[r][i]
            s = scores[i, [perm[c] for c in cells]]
            p = np.exp(s - s.max())
            p /= p.sum()
            ax.imshow(p.reshape(n, n), cmap="viridis", vmin=0)
            draw_walls(ax, example)

            for cell, d in dist.items():          # orange circle: cells at distance = thought index
                if d == i + 1:
                    row, col = cell_position(cell)
                    ax.plot(col, row, "o", color="orange", ms=5, mfc="none", mew=1.5)
            for name, cell, color in [("S", example["root"], "cyan"), ("Z", example["target"], "lime"),
                                      ("X", example["neg_target"], "red")]:
                row, col = cell_position(cell)
                ax.text(col, row, name, ha="center", va="center", color=color, fontsize=10, weight="bold")

            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"Gedanke {i + 1}", fontsize=9)
        axs[r][0].set_ylabel(f"d={example['dist']}, {'richtig' if is_correct(logits, example) else 'falsch'}",
                             fontsize=9)

    fig.suptitle(f"Schritt {step} – Softmax über die Felder von <Gedanke, Feld-Embedding>; "
                 f"orange = Felder mit Entfernung = Gedankennummer", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print("Bild ->", path)


def group_means(scores, examples, cfg):
    C = cfg["gedanken"]
    total = np.zeros((C, len(GROUPS)))
    count = np.zeros((C, len(GROUPS)))

    for b, example in enumerate(examples):
        n, perm = example["n"], example["perm"]
        dist = distances(example)
        path = {int(k): v[0] for k, v in example["neighbor_k"].items()}
        target, decoy = example["target"], example["neg_target"]

        for i in range(C):
            t = i + 1
            for cell in (cell_id(row, col) for row in range(n) for col in range(n)):
                d = dist.get(cell)
                if cell == target:
                    groups = [5]
                elif cell == decoy:
                    groups = [6]
                elif d is None:
                    groups = [4]
                else:
                    groups = (([0] if d <= t else []) + ([1] if d == t else []) + ([3] if d > t else [])
                              + ([2] if path.get(t) == cell else []))
                for g in groups:
                    total[i, g] += scores[b, i, perm[cell]]
                    count[i, g] += 1

    means = total / np.maximum(count, 1)
    print("\nMittleres Skalarprodukt <Gedanke, Feld-Embedding> (wie Zhu et al. Tab. 5)")
    print("Gedanke " + "".join(f"{name:>13}" for name in GROUPS))
    for i in range(C):
        print(f"{i + 1:>7} " + "".join(f"{means[i, g]:>13.2f}" if count[i, g] else f"{'–':>13}"
                                       for g in range(len(GROUPS))))
    return means


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--n", type=int, default=None, help="Labyrinthgröße (Standard: die größte)")
    parser.add_argument("--d", type=int, default=4, help="Bilder für Beispiele mit dieser Entfernung")
    parser.add_argument("--anzahl", dest="count", type=int, default=4,
                        help="so viele Beispiele im Bild (die ersten richtig beantworteten)")
    parser.add_argument("--gruppen", dest="n_group_examples", type=int, default=1000,
                        help="so viele Val-Beispiele für die Gruppen (0 = aus)")
    parser.add_argument("--geraet", dest="device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)

    model, cfg, step = load_model(args.checkpoint, device)
    assert cfg["modus"] == "coconut", "Heatmaps gibt es nur im Coconut-Modus"
    val, examples = load_val(cfg, args.n)
    run_dir = args.checkpoint.rsplit("/", 1)[0]
    n = examples[0]["n"]

    # Image: the first correctly answered examples at distance d
    chosen = []
    for k in [i for i, example in enumerate(examples) if example["dist"] == args.d]:
        scores, logits = thought_scores(model, val["ids"][k:k + 1], cfg, device)
        if is_correct(logits[0], examples[k]):
            chosen.append((scores[0], logits[0], examples[k]))
        if len(chosen) == args.count:
            break
    if chosen:
        draw_image(chosen, cfg, step, f"{run_dir}/heatmap_s{step}_{n}x{n}_d{args.d}.png")

    # Group table
    if args.n_group_examples:
        m = min(args.n_group_examples, len(examples))
        parts = [thought_scores(model, val["ids"][s:min(s + 100, m)], cfg, device)[0] for s in range(0, m, 100)]
        means = group_means(np.concatenate(parts), examples[:m], cfg)
        np.savetxt(f"{run_dir}/gruppen_s{step}_{n}x{n}.csv", means, delimiter=",", header=",".join(GROUPS), fmt="%.4f")


if __name__ == "__main__":
    main()
