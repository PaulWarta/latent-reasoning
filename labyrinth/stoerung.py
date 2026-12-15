"""
Perturbation experiment (edge-list versions v2-v5): does the Coconut model need its thoughts?
Every thought is replaced before it is fed back by
  normal     : nothing changed
  null       : zero vector
  rauschen   : random vector with the same length ("noise")
  mittel     : mean of all thoughts in the batch at this position (maze-specific information removed)
  vertauscht : thoughts of ANOTHER maze from the batch ("swapped")
If the accuracy hardly drops under perturbation, the model ignores its thoughts.

Usage (from labyrinth/):   python stoerung.py laeufe/coconut_v3_s0/letzter.pt
"""
import argparse

import numpy as np
import torch

from heatmap import load_model, load_val
from modell import forward_pass


def make_perturbation(kind, generator):
    if kind == "normal":
        return None

    def perturb(i, h):                                  # h: (B, 1, D)
        if kind == "null":
            return torch.zeros_like(h)
        if kind == "rauschen":
            noise = torch.randn(h.shape, generator=generator, device="cpu").to(h.device)
            return noise / noise.norm(dim=-1, keepdim=True) * h.norm(dim=-1, keepdim=True)
        if kind == "mittel":
            return h.mean(dim=0, keepdim=True).expand_as(h)
        if kind == "vertauscht":
            return torch.roll(h, shifts=1, dims=0)
        raise ValueError(kind)

    return perturb


@torch.no_grad()
def accuracy_by_distance(model, data, cfg, device, perturb, batch_size=250):
    count = len(data["dist"])
    correct = np.zeros(count, dtype=bool)
    for s in range(0, count, batch_size):
        ids = torch.from_numpy(data["ids"][s:s + batch_size].astype(np.int64)).to(device)
        target = torch.from_numpy(data["target"][s:s + batch_size]).to(device)
        neg = torch.from_numpy(data["neg"][s:s + batch_size]).to(device)
        logits, _ = forward_pass(model, ids, "coconut", cfg["gedanken"], perturb=perturb,
                                 with_answer_token=cfg.get("antwort_token", True))
        is_correct = logits.gather(1, target[:, None]) > logits.gather(1, neg[:, None])
        correct[s:s + batch_size] = is_correct.squeeze(1).cpu().numpy()
    return correct.mean(), {int(d): correct[data["dist"] == d].mean() for d in np.unique(data["dist"])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--geraet", dest="device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)

    model, cfg, step = load_model(args.checkpoint, device)
    assert cfg["modus"] == "coconut"
    generator = torch.Generator().manual_seed(0)
    run_dir = args.checkpoint.rsplit("/", 1)[0]

    rows = []
    for n in sorted(cfg["groessen"]):
        val, _ = load_val(cfg, n)
        print(f"\n{n}x{n} (Schritt {step}), Accuracy pro Entfernung:")
        dists = sorted(np.unique(val["dist"]))
        print(f"{'Störung':<11} {'gesamt':>7} " + " ".join(f"{'d' + str(d):>5}" for d in dists))

        for kind in ["normal", "null", "rauschen", "mittel", "vertauscht"]:
            overall, per_dist = accuracy_by_distance(model, val, cfg, device, make_perturbation(kind, generator))
            print(f"{kind:<11} {overall:>7.3f} " + " ".join(f"{per_dist[d]:>5.2f}" for d in dists), flush=True)
            rows.append([n, kind, overall] + [per_dist[d] for d in dists])

    with open(f"{run_dir}/stoerung_s{step}.csv", "w") as f:
        for row in rows:
            f.write(",".join(str(x) for x in row) + "\n")
    print(f"\n-> {run_dir}/stoerung_s{step}.csv")


if __name__ == "__main__":
    main()
