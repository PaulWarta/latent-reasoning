"""
Training v6 (grid input, target = reachable cells). See raster.py and modell_raster.py.

Loss: BCE per cell ("reachable from the start?") at the last position.
  `anytime: true` -> additionally at every position after the grid (Q and every thought), averaged.
Thought curriculum: `stufen: [[C, duration], ...]` = C thoughts for `duration` steps; the last stage runs until the end.
Evaluation per cell, grouped by BFS distance to S (e1, e2, ...), unreachable cells (un),
  bal = mean of reachable/unreachable accuracy, exakt = whole set correct, zx = old target/decoy question
  (score Z > score X).

The YAML config keys and the metric names (CSV columns) are kept in German, because they are stored in
checkpoints, configs and result files.

Run (from labyrinth/):  python train_raster.py configs/v6/r4_coconut_v6.yaml   (resumes from letzter.pt)
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from modell_raster import GridModel
from raster import load
from train import get_device

DIST_GROUPS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 99)]   # distance groups for the evaluation
# Grids from 16x16 on (paths up to ~120): finer groups for far cells. Smaller grids unchanged (old verlauf.csv).
DIST_GROUPS_LARGE = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 999)]


def thoughts_at_step(stages, step):
    """stages = [[C, duration], ...]; the last stage has no end."""
    stage_end = 0
    for C, duration in stages[:-1]:
        stage_end += duration
        if step < stage_end:
            return C
    return stages[-1][0]


def load_like_training(cfg, count, seed=123456):
    """Mazes generated with the same settings as in the training run of `cfg` (default seed = validation)."""
    n = cfg["n"]
    return load(cfg.get("labyrinth_n", n), count, cfg.get("d_min", 1), cfg["d_max"], seed=seed,
                variable=cfg.get("variabel", False), frame=n)


def to_torch(data, device, idx=None):
    select = (lambda a: a[idx]) if idx is not None else (lambda a: a)
    return (torch.from_numpy(select(data["walls"]).astype(np.int64)).to(device),
            torch.from_numpy(select(data["start"]).astype(np.int64)).to(device),
            torch.from_numpy(select(data["cell_dist"]).astype(np.int64)).to(device))


def targets_to_torch(data, device, idx=None):
    """(B, 2): local cell indices of Z (column 0, reachable) and X (column 1, not reachable)"""
    select = (lambda a: a[idx]) if idx is not None else (lambda a: a)
    pairs = np.stack([select(data["target"]), select(data["decoy"])], 1)
    return torch.from_numpy(pairs.astype(np.int64)).to(device)


@torch.no_grad()
def predict(model, data, n, mode, C, device, batch_size=500, perturb=None, targets=False):
    """Logits at all positions after the grid: (N, C+1, n*n), on the CPU.
    targets=True: Z and X are marked in the grid (v6z)."""
    model.eval()
    parts = []
    for s in range(0, len(data["start"]), batch_size):
        walls, start, _ = to_torch(data, device, slice(s, s + batch_size))
        target_pairs = targets_to_torch(data, device, slice(s, s + batch_size)) if targets else None
        logits, _ = model(walls, start, n, mode, C, perturb=perturb, targets=target_pairs)
        parts.append(logits.float().cpu())
    model.train()
    return torch.cat(parts)


def metrics(logits, data):
    """logits: (N, n*n) logits of one position"""
    dist = torch.from_numpy(data["cell_dist"].astype(np.int64))
    reachable = dist >= 0
    correct = (logits > 0) == reachable

    result = {"bal": 0.5 * (correct[reachable].float().mean() + correct[~reachable].float().mean()).item(),
              "exakt": correct.all(1).float().mean().item()}

    target, decoy = torch.from_numpy(data["target"]), torch.from_numpy(data["decoy"])
    result["zx"] = (logits.gather(1, target[:, None]) > logits.gather(1, decoy[:, None])).float().mean().item()
    result["un"] = correct[~reachable].float().mean().item()

    for a, b in (DIST_GROUPS_LARGE if dist.shape[1] > 144 else DIST_GROUPS):
        in_group = (dist >= a) & (dist <= b)
        if in_group.any():
            result[f"e{a}" if a == b else f"e{a}-{b}"] = correct[in_group].float().mean().item()
    return result


def _weighted_by_start_distance(group, reference, dist_s, correct, max_dist):
    """Accuracy on `reference`, reweighted so that its distribution of start distances matches `group`."""
    count, total = 0.0, 0.0
    for d in range(1, max_dist + 1):
        in_group, in_reference = group & (dist_s == d), reference & (dist_s == d)
        if in_group.any() and in_reference.any():
            count += in_group.sum().item()
            total += in_group.sum().item() * correct[in_reference].float().mean().item()
    return count, total


def directedness(logits, data, n):
    """Directedness (v6z): does the thought prefer the path S->Z over side branches at the same distance?
    logits: (N, n*n) logits of one position. Groups (S, Z, X themselves excluded):
      weg      reachable cells on the (unique) path S->Z
      abseits  reachable cells NOT on the path, reweighted to the same distance distribution as 'weg'
      fern     reachable, farther from S than Z
      un_ohneX unreachable (without X)
    Directed search: weg > abseits (undirected BFS: weg = abseits)."""
    if "target_cell_dist" not in data:        # distance to Z, computed once and cached in the dict
        from raster import distances_from
        data["target_cell_dist"] = np.stack([distances_from(w, n, z) for w, z in zip(data["walls"], data["target"])])

    dist_s = torch.from_numpy(data["cell_dist"].astype(np.int64))
    dist_z = torch.from_numpy(data["target_cell_dist"])
    path_len = torch.from_numpy(data["target_dist"].astype(np.int64))[:, None]
    correct = (logits > 0) == (dist_s >= 0)

    on_path = (dist_s > 0) & (dist_z > 0) & (dist_s + dist_z == path_len)
    off_path = (dist_s > 0) & (dist_z > 0) & ~on_path
    not_decoy = torch.ones_like(dist_s, dtype=torch.bool)
    not_decoy[torch.arange(len(not_decoy)), torch.from_numpy(data["decoy"].astype(np.int64))] = False

    result = {"weg": correct[on_path].float().mean().item()}
    count, total = _weighted_by_start_distance(on_path, off_path, dist_s, correct, int(path_len.max()))
    result["abseits"] = total / count
    result["fern"] = correct[(dist_s > path_len) & (dist_z > 0)].float().mean().item()
    result["un_ohneX"] = correct[(dist_s < 0) & not_decoy].float().mean().item()

    # Search from Z as well (bidirectional)? Reachable cells close to Z (dist_z 1..3) vs. cells at the same
    # start distance that are farther from Z (dist_z > 3), reweighted to the same start-distance distribution.
    near_z, far_z = (dist_s > 0) & (dist_z > 0) & (dist_z <= 3), (dist_s > 0) & (dist_z > 3)
    result["nahZ"] = correct[near_z].float().mean().item()
    count, total = _weighted_by_start_distance(near_z, far_z, dist_s, correct, int(dist_s.max()))
    result["weitZ"] = total / max(count, 1)
    return result


def halting_distribution(halt_logits):
    """Ponder (PonderNet, Banino et al. 2021): lambda_k = P(halt at position k | not halted before).
    p_k = lambda_k * prod_{j<k}(1 - lambda_j); the last position gets all remaining mass (upper bound).
    halt_logits (B, K) -> p (B, K), rows sum to 1. Position k = answer after k thoughts (k = 0: Q)."""
    lam = torch.sigmoid(halt_logits.float())
    not_halted = torch.cumprod(torch.cat([torch.ones_like(lam[:, :1]), 1 - lam[:, :-1]], 1), 1)
    p = lam * not_halted
    return torch.cat([p[:, :-1], not_halted[:, -1:]], 1)


@torch.no_grad()
def ponder_evaluate(model, data, n, C, device, batch_size=500):
    """Per maze: halt at the first position where the cumulative halting probability is >= 0.5
    (median of the halting distribution). Returns logits at that position (N, n*n), halting position (N,),
    expected number of thoughts (N,), logits at all positions (N, C+1, n*n)."""
    model.eval()
    all_logits, all_p = [], []
    for s in range(0, len(data["start"]), batch_size):
        walls, start, _ = to_torch(data, device, slice(s, s + batch_size))
        logits, _ = model(walls, start, n, "coconut", C)
        all_logits.append(logits.float().cpu())
        all_p.append(halting_distribution(model.halt(model.last_outputs)).cpu())
    model.train()

    logits, p = torch.cat(all_logits), torch.cat(all_p)
    halt_at = (p.cumsum(1) >= 0.5).float().argmax(1)
    expected = (p * torch.arange(p.shape[1])).sum(1)
    return logits[torch.arange(len(logits)), halt_at], halt_at, expected, logits


def _append_csv(path, row):
    is_new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    cfg = yaml.safe_load(open(parser.parse_args().config))
    print("Config:", cfg, flush=True)

    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    device = get_device()
    n, mode = cfg["n"], cfg["modus"]
    stages = cfg["stufen"] if mode != "ohne" else [[0, 1]]

    # ---- data ----
    d_min = cfg.get("d_min", 1)                 # BFS distance S->Z lies in [d_min, d_max]
    variable = cfg.get("variabel", False)       # reachable set of 4..60 cells instead of ~half (easy and hard)
    # Generalization A: `labyrinth_n` < n -> maze of this size at a random place in the n x n grid (rest closed)
    maze_n = cfg.get("labyrinth_n", n)
    train_np = load(maze_n, cfg["train_anzahl"], d_min, cfg["d_max"], seed=cfg["daten_seed"],
                    variable=variable, frame=n)

    # Generalization B: `max_menge` -> train only on mazes with at most this many reachable cells
    if cfg.get("max_menge"):
        keep = (train_np["cell_dist"] >= 0).sum(1) <= int(cfg["max_menge"])
        train_np = {k: v[keep] for k, v in train_np.items()}
        print(f"max_menge {cfg['max_menge']}: {keep.sum()} von {len(keep)} Labyrinthen behalten", flush=True)

    train = {k: torch.from_numpy(v.astype(np.int64)) for k, v in train_np.items()
             if k in ("walls", "start", "cell_dist", "target", "decoy")}

    # v6z: `ziele: true` = Z and X are marked in the grid. `ziel_loss`: "zx" = loss only on "Z reachable, X not",
    # "menge" = full loss over all cells. Default: zx when marked (as in z8/z8s), otherwise menge.
    targets_marked = cfg.get("ziele", False)
    zx_loss = cfg.get("ziel_loss", "zx" if targets_marked else "menge") == "zx"
    report_targets = targets_marked or zx_loss      # print the directedness metrics
    print(f"Ziele markiert: {targets_marked}, Loss: {'nur Z/X' if zx_loss else 'ganze Menge'}", flush=True)

    val = load(maze_n, cfg["val_anzahl"], d_min, cfg["d_max"], seed=123456, variable=variable, frame=n)

    # Ponder: the model chooses after how many thoughts it answers (0..C, C = upper bound from `stufen`).
    # Loss = sum_k p_k * BCE_k  +  ponder_preis * E[number of thoughts]. Only the answer where the model halts
    # (with probability p_k) is graded; every thought costs a small price.
    ponder, ponder_price = cfg.get("ponder", False), float(cfg.get("ponder_preis", 0.0))
    n_train = len(train["start"])
    print(f"Daten: {n_train} Train, {len(val['start'])} Val, "
          f"Anteil erreichbar {(train_np['cell_dist'] >= 0).mean():.2f}", flush=True)

    # ---- model and optimizer ----
    model = GridModel(cfg["n_layer"], cfg["n_head"], cfg["n_embd"], n_max=cfg.get("n_max", 8)).to(device)
    model.clock.fill_(bool(cfg.get("uhr", True)))   # false: all thoughts with the same step embedding
    print(f"Parameter: {sum(q.numel() for q in model.parameters()) / 1e6:.1f} M, Gerät {device}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))

    run_dir = os.path.join(cfg["save_path"], cfg["name"])
    os.makedirs(run_dir, exist_ok=True)
    ckpt_path, csv_path = os.path.join(run_dir, "letzter.pt"), os.path.join(run_dir, "verlauf.csv")

    first_step = 0
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model"], strict=False)   # strict=False: checkpoints from before target_mark
        optimizer.load_state_dict(ckpt["opt"])
        first_step = ckpt["schritt"]
        print(f"Fortsetzen ab Schritt {first_step}", flush=True)
    elif cfg.get("init_von"):                   # continue training from another run (fresh optimizer)
        ckpt = torch.load(cfg["init_von"], map_location="cpu", weights_only=False)
        missing = model.load_state_dict(ckpt["model"], strict=False)
        print(f"Init von {cfg['init_von']} (Schritt {ckpt['schritt']}), neu: {missing.missing_keys}", flush=True)
    model.clock.fill_(bool(cfg.get("uhr", True)))   # after loading: the config decides, not the checkpoint

    wandb_run = None
    if cfg.get("wandb", True):                  # on by default; without login: WANDB_MODE=offline, later wandb sync
        try:
            import wandb
            os.environ.setdefault("WANDB_MODE", "offline")
            wandb_run = wandb.init(project=cfg.get("wandb_project", "latent-reasoning-labyrinth"), name=cfg["name"],
                                   id=cfg["name"], resume="allow", config=cfg, dir=run_dir)
        except Exception as e:                  # logging must never stop the training
            print(f"wandb nicht verfügbar: {e}", flush=True)
            wandb_run = None

    # ---- training loop ----
    t0, sums, n_logged, previous_C = time.time(), np.zeros(4), 0, None
    for step in range(first_step, cfg["schritte"]):
        C = thoughts_at_step(stages, step)
        if C != previous_C:
            print(f"### Schritt {step}: {C} Gedanken", flush=True)
            previous_C = C

        idx = torch.from_numpy(rng.integers(0, n_train, cfg["batch"]))
        walls, start, dist = (train[key][idx].to(device) for key in ("walls", "start", "cell_dist"))
        labels = (dist >= 0).float()

        for group in optimizer.param_groups:     # linear warmup, then constant
            group["lr"] = float(cfg["lr"]) * min(1.0, (step + 1) / cfg.get("warmup", 1))

        target_pairs = torch.stack([train["target"][idx], train["decoy"][idx]], 1).to(device) if report_targets else None

        # forward
        if mode == "cot":                        # gold chain: token k = cells with distance <= hops*k
            limits = torch.arange(1, C + 2, device=device) * int(cfg["cot_hops"])
            gold = ((dist.unsqueeze(1) >= 0) & (dist.unsqueeze(1) <= limits[None, :, None])).float()   # (B, C+1, R)
            logits, _ = model(walls, start, n, mode, C, gold_sets=gold[:, :C])
        else:
            logits, _ = model(walls, start, n, mode, C, targets=target_pairs if targets_marked else None)

        if zx_loss:                              # only the two cells Z and X: Z -> 1, X -> 0
            logits = logits.gather(2, target_pairs.unsqueeze(1).expand(-1, logits.shape[1], -1))   # (B, K, 2)
            labels = torch.tensor([1.0, 0.0], device=device).expand(logits.shape[0], 2)

        # loss
        if ponder:
            p_halt = halting_distribution(model.halt(model.last_outputs))                          # (B, K)
            bce = F.binary_cross_entropy_with_logits(logits, labels.unsqueeze(1).expand_as(logits),
                                                     reduction="none").mean(2)
            expected_thoughts = (p_halt * torch.arange(logits.shape[1], device=device)).sum(1)
            loss = (p_halt * bce).sum(1).mean() + ponder_price * expected_thoughts.mean()
        elif mode == "cot":                      # normal CoT loss: every token of the chain is predicted
            loss = F.binary_cross_entropy_with_logits(logits, gold)
        elif cfg.get("anytime", False):
            loss = F.binary_cross_entropy_with_logits(logits, labels.unsqueeze(1).expand_as(logits))
        else:
            loss = F.binary_cross_entropy_with_logits(logits[:, -1], labels)

        # update
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # ---- logging ----
        with torch.no_grad():
            correct = (logits[:, -1] > 0) == (labels > 0)
            sums += [loss.item(), correct.float().mean().item(), correct.all(1).float().mean().item(),
                     expected_thoughts.mean().item() if ponder else C]
        n_logged += 1

        if (step + 1) % cfg["log_alle"] == 0:
            seconds = (time.time() - t0) / n_logged
            print(f"Schritt {step + 1}  C={C}  Loss {sums[0] / n_logged:.4f}  Feld-Acc {sums[1] / n_logged:.3f}  "
                  f"exakt {sums[2] / n_logged:.3f}  Gedanken {sums[3] / n_logged:.2f}  {seconds:.3f} s/Schritt",
                  flush=True)
            if wandb_run:
                wandb_run.log({"train/loss": sums[0] / n_logged, "train/feld_acc": sums[1] / n_logged,
                               "train/exakt": sums[2] / n_logged, "train/gedanken": sums[3] / n_logged,
                               "train/lr": optimizer.param_groups[0]["lr"], "train/s_pro_schritt": seconds},
                              step=step + 1)
            t0, sums, n_logged = time.time(), np.zeros(4), 0

        # ---- evaluation and checkpoint ----
        if (step + 1) % cfg["eval_alle"] == 0 or step + 1 == cfg["schritte"]:
            if ponder:
                val_logits, halt_at, expected, _ = ponder_evaluate(model, val, n, C, device)
                result = metrics(val_logits, val)
                set_size = torch.from_numpy((val["cell_dist"] >= 0).sum(1))
                result["gedanken"], result["gedanken_erw"] = halt_at.float().mean().item(), expected.mean().item()
                for a, b in [(1, 10), (11, 25), (26, 45), (46, 64)]:     # halting step by size of the reachable set
                    in_range = (set_size >= a) & (set_size <= b)
                    result[f"g_{a}-{b}"] = halt_at[in_range].float().mean().item()
            else:
                val_logits = predict(model, val, n, mode, C, device, targets=targets_marked)[:, -1]
                result = metrics(val_logits, val)
            if report_targets:
                result.update(directedness(val_logits, val, n))

            print(f"== Eval Schritt {step + 1} C={C}: " + " ".join(f"{a}:{b:.2f}" for a, b in result.items()),
                  flush=True)
            row = {"schritt": step + 1, "gedanken": C, **result}
            _append_csv(csv_path, row)
            if wandb_run:
                wandb_run.log({f"val/{a}": b for a, b in row.items() if a != "schritt"}, step=step + 1)

            torch.save({"model": model.state_dict(), "opt": optimizer.state_dict(), "schritt": step + 1,
                        "cfg": cfg, "gedanken": C}, ckpt_path)

    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    main()
