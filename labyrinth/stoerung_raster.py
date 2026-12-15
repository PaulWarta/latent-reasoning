"""
v6 perturbation test: does Coconut use its thoughts? Read out at the last position (after thought C).

Kinds (applied to ALL thoughts before they are fed back):
  normal      no perturbation
  null        thought = 0 (only the step embedding remains)
  rauschen    random vector with the same norm ("noise")
  mittel      mean of the thoughts over all mazes (per thought index) -> "typical" thought without content
  vertauscht  clean thoughts of ANOTHER maze ("swapped"; cleanest test: real thoughts, wrong content)
Additionally "nur_Gk": only thought k swapped, all others real -> which thought carries the answer?
Reference "Q": readout at Q (before all thoughts).

  python stoerung_raster.py laeufe/v6/r8_coconut_any_v6/letzter.pt [--C 8]
Writes stoerung.csv into the run folder.
"""
import argparse
import csv
import os

import torch

from modell_raster import load_grid_model
from train import get_device
from train_raster import load_like_training, metrics, targets_to_torch, to_torch


@torch.no_grad()
def run_perturbed(model, val, n, C, device, kind, batch_size=500, single_k=None, targets=False):
    generator = torch.Generator().manual_seed(0)
    parts = []
    for s in range(0, len(val["start"]), batch_size):
        walls, start, _ = to_torch(val, device, slice(s, s + batch_size))
        B = walls.shape[0]
        target_pairs = targets_to_torch(val, device, slice(s, s + batch_size)) if targets else None

        _, clean = model(walls, start, n, "coconut", C, targets=target_pairs)   # (B, C, D) real thoughts
        other_maze = (torch.arange(B) + 1) % B                                 # maze i gets the thoughts of i+1
        mean_thought = clean.mean(0, keepdim=True)

        def perturb(k, h):
            if kind == "null":
                return torch.zeros_like(h)
            if kind == "rauschen":
                noise = torch.randn(h.shape, generator=generator).to(device)
                return noise / noise.norm(dim=-1, keepdim=True) * h.norm(dim=-1, keepdim=True)
            if kind == "mittel":
                return mean_thought[:, k:k + 1].expand_as(h)
            if kind == "vertauscht" or (kind == "einzeln" and k == single_k):
                return clean[other_maze, k:k + 1]
            return h

        logits, _ = model(walls, start, n, "coconut", C, perturb=None if kind == "normal" else perturb,
                          targets=target_pairs)
        parts.append(logits.float().cpu())
    return torch.cat(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt")
    parser.add_argument("--C", type=int, default=None)
    args = parser.parse_args()

    device = get_device()
    model, ckpt, cfg = load_grid_model(args.ckpt)
    assert cfg["modus"] == "coconut"
    model.to(device).eval()
    n, C = cfg["n"], (args.C if args.C is not None else ckpt.get("gedanken", 0))
    val = load_like_training(cfg, 2000)
    targets = cfg.get("ziele", False)

    rows = []
    normal = run_perturbed(model, val, n, C, device, "normal", targets=targets)
    for name, logits in [("Q (vor Gedanken)", normal[:, 0]), ("normal", normal[:, -1])]:
        rows.append({"art": name, **metrics(logits, val)})

    for kind in ["null", "rauschen", "mittel", "vertauscht"]:
        logits = run_perturbed(model, val, n, C, device, kind, targets=targets)[:, -1]
        rows.append({"art": kind, **metrics(logits, val)})

    for k in range(C):
        logits = run_perturbed(model, val, n, C, device, "einzeln", single_k=k, targets=targets)[:, -1]
        rows.append({"art": f"nur_G{k + 1}", **metrics(logits, val)})

    for row in rows:
        print(f"{row['art']:>17}  " + " ".join(f"{x}:{v:.2f}" for x, v in row.items() if x != "art"), flush=True)

    path = os.path.join(os.path.dirname(args.ckpt), "stoerung.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("->", path)


if __name__ == "__main__":
    main()
