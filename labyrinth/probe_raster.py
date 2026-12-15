"""
v6: linear probe per position (Q, G1, ..., GC). Independent of the built-in readout h . F[cell]:
In end-loss runs the intermediate positions were never trained to be read out, so the built-in readout can be
"misaligned" there although the information is in the thought. The probe (Linear 768 -> n*n, BCE) is trained per
position on its own mazes and evaluated on the validation mazes (metrics + directedness).

  python probe_raster.py laeufe/v6/r8_coconut_v6/letzter.pt [--train 20000] [--epochen 30]
Writes probe.csv into the run folder.
"""
import argparse
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F

from modell_raster import GridModel, load_grid_model
from train import get_device
from train_raster import directedness, load_like_training, metrics, targets_to_torch, to_torch


@torch.no_grad()
def hidden_states(model, data, n, C, device, targets, batch_size=500, mode="coconut"):
    """Outputs after ln_f at Q, G1..GC: (N, C+1, D) on the CPU (hook on ln_f; the grid does not call ln_f)."""
    collected, parts = [], []
    hook = model.ln_f.register_forward_hook(lambda module, inputs, output: collected.append(output))

    for s in range(0, len(data["start"]), batch_size):
        walls, start, _ = to_torch(data, device, slice(s, s + batch_size))
        target_pairs = targets_to_torch(data, device, slice(s, s + batch_size)) if targets else None
        collected.clear()
        model(walls, start, n, mode, C, targets=target_pairs)
        parts.append(torch.cat(collected, 1).float().cpu())

    hook.remove()
    return torch.cat(parts)


def train_probe(features, labels, device, epochs):
    torch.manual_seed(0)
    probe = torch.nn.Linear(features.shape[1], labels.shape[1]).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    X, Y = features.to(device), labels.to(device)

    for _ in range(epochs):
        for idx in torch.randperm(len(X), device=device).split(512):
            loss = F.binary_cross_entropy_with_logits(probe(X[idx]), Y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return probe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ckpt")
    parser.add_argument("--train", dest="n_train", type=int, default=20000)
    parser.add_argument("--epochen", dest="epochs", type=int, default=30)
    parser.add_argument("--zufall", dest="untrained", action="store_true",
                        help="Kontrolle: gleiche Architektur, untrainierte Gewichte")
    args = parser.parse_args()

    device = get_device()
    model, ckpt, cfg = load_grid_model(args.ckpt)
    if args.untrained:   # same initialization as in training, nothing learned
        torch.manual_seed(0)
        model = GridModel(cfg["n_layer"], cfg["n_head"], cfg["n_embd"], n_max=cfg.get("n_max", 8))
    model.to(device).eval()

    n, C, targets, mode = cfg["n"], ckpt.get("gedanken", 0), cfg.get("ziele", False), cfg["modus"]
    probe_train = load_like_training(cfg, args.n_train, seed=777)   # own probe training data (not train, not val)
    val = load_like_training(cfg, 2000)

    H_train = hidden_states(model, probe_train, n, C, device, targets, mode=mode)
    H_val = hidden_states(model, val, n, C, device, targets, mode=mode)
    y_train = torch.from_numpy((probe_train["cell_dist"] >= 0).astype(np.float32))

    rows = []
    for k in range(C + 1):
        probe = train_probe(H_train[:, k], y_train, device, args.epochs)
        with torch.no_grad():
            logits = probe(H_val[:, k].to(device)).cpu()

        result = {**metrics(logits, val), **directedness(logits, val, n)}
        name = "Q" if k == 0 else f"G{k}"
        print(f"{name:>3}  " + " ".join(f"{x}:{v:.2f}" for x, v in result.items()), flush=True)
        rows.append({"position": name, **result})

    path = os.path.join(os.path.dirname(args.ckpt), "probe_zufall.csv" if args.untrained else "probe.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("->", path)


if __name__ == "__main__":
    main()
