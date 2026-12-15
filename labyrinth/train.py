"""
Training for the edge-list task (v2-v5). Loss only on the answer, no solution paths.

Changes compared to v2:
  - Curriculum over size AND distance: stages [n, d_max], e.g. first 4x4 with d<=2, ..., finally 6x6 with d<=8.
    Next stage when the train accuracy over `stufe_fenster` steps is >= `stufe_schwelle` (at the latest after
    `stufe_max_schritte`). A fraction `alt_anteil` of the batches comes from earlier stages (so nothing is forgotten).
    A batch always contains only one maze size (equally long sequences, no padding).
  - Loss "zwei": softmax only over the two targets (target vs. decoy), not over all 72 tokens.
  - Data v3: both regions almost the same size (see daten.py).
  - v4: data with random cell names (`daten_version: 4`); `pos_offset: true` shifts every training batch
    to a random start position (0 .. n_positions - sequence length). Evaluation always uses offset 0.
  - v5: `daten_version: 5`, one position per edge (sum embedding, see daten.py / modell.embed).
  - `antwort_token: false`: no [A], answer at the last position (see modell.forward_pass, with_answer_token).
  - Thought curriculum: stages may have a third number, [n, d_max, C] = number of thoughts/pauses in this stage
    (C grows stage by stage as in the Coconut paper, but without language steps). All batches, including those from
    earlier stages, use the C of the CURRENT stage. Without a third number `gedanken` from the config applies.

Run (from labyrinth/):   python train.py configs/coconut_v3.yaml
Resumes if the run folder contains a letzter.pt.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from daten import load, prefix_length
from modell import build_model, forward_pass


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Curriculum:
    def __init__(self, cfg, stage=0, stage_start=0):
        # stage = (n, d_max, C); without C, cfg["gedanken"] applies
        self.stages = [tuple(s) if len(s) == 3 else (s[0], s[1], cfg["gedanken"]) for s in cfg["curriculum_stufen"]]
        self.threshold, self.window = cfg["stufe_schwelle"], cfg["stufe_fenster"]
        self.min_steps, self.max_steps = cfg["stufe_min_schritte"], cfg["stufe_max_schritte"]
        self.old_fraction = cfg.get("alt_anteil", 0.0)
        self.stage, self.stage_start, self.accuracies = stage, stage_start, []

    def sample_stage(self, rng):
        """Which stage provides this batch? Usually the current one, with probability alt_anteil an earlier one."""
        if self.stage > 0 and rng.random() < self.old_fraction:
            return self.stages[rng.integers(0, self.stage)]
        return self.stages[self.stage]

    def report(self, step, accuracy, was_current):
        if not was_current:
            return
        self.accuracies = (self.accuracies + [accuracy])[-self.window:]
        duration = step - self.stage_start

        if self.stage + 1 < len(self.stages) and duration >= self.min_steps:
            good = len(self.accuracies) == self.window and np.mean(self.accuracies) >= self.threshold
            if good or duration >= self.max_steps:
                reason = "Schwelle erreicht" if good else "Höchstdauer"
                self.stage, self.stage_start, self.accuracies = self.stage + 1, step, []
                n, d_max, C = self.stages[self.stage]
                print(f"### Schritt {step}: nächste Stufe {n}x{n}, d_max {d_max}, Gedanken {C} ({reason})", flush=True)

    @property
    def C(self):
        return self.stages[self.stage][2]


def answer_loss(logits, target, neg, kind):
    """Returns loss and fraction correct (target logit > decoy logit)"""
    two = torch.stack([logits.gather(1, target[:, None]).squeeze(1),
                       logits.gather(1, neg[:, None]).squeeze(1)], dim=1)   # (B, 2): column 0 = correct
    accuracy = (two[:, 0] > two[:, 1]).float().mean()
    if kind == "zwei":
        loss = F.cross_entropy(two, torch.zeros_like(target))
    else:
        loss = F.cross_entropy(logits, target)
    return loss, accuracy


@torch.no_grad()
def evaluate(model, data, cfg, device, C, batch_size=256):
    model.eval()
    count = len(data["dist"])
    correct = np.zeros(count, dtype=bool)
    for s in range(0, count, batch_size):
        ids = torch.from_numpy(data["ids"][s:s + batch_size].astype(np.int64)).to(device)
        target = torch.from_numpy(data["target"][s:s + batch_size]).to(device)
        neg = torch.from_numpy(data["neg"][s:s + batch_size]).to(device)
        logits, _ = forward_pass(model, ids, cfg["modus"], C, with_answer_token=cfg.get("antwort_token", True))
        is_correct = logits.gather(1, target[:, None]) > logits.gather(1, neg[:, None])
        correct[s:s + batch_size] = is_correct.squeeze(1).cpu().numpy()
    model.train()

    result = {"acc": float(correct.mean())}
    for d in np.unique(data["dist"]):
        result[f"d{d}"] = float(correct[data["dist"] == d].mean())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    cfg = yaml.safe_load(open(parser.parse_args().config))
    print("Config:", cfg, flush=True)

    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    device = get_device()
    print("Gerät:", device, flush=True)

    # Data per size: training (depends only on daten_seed) and fixed validation
    sizes = sorted({s[0] for s in cfg["curriculum_stufen"]})
    C_max = max([s[2] for s in cfg["curriculum_stufen"] if len(s) == 3] + [cfg["gedanken"]])
    version = cfg.get("daten_version", 3)
    train, val = {}, {}
    for n in sizes:
        size_cfg = cfg["groessen"][n]
        data = load(n, size_cfg["train_anzahl"], 1, size_cfg["d_train_max"], seed=cfg["daten_seed"], version=version)
        train[n] = {"ids": torch.from_numpy(data["ids"].astype(np.int64)), "target": torch.from_numpy(data["target"]),
                    "neg": torch.from_numpy(data["neg"]), "dist": data["dist"]}
        val[n] = load(n, cfg["val_anzahl"], 1, size_cfg["d_test_max"], seed=123456, version=version)
    pools = {}  # (n, d_max) -> indices

    max_len = max(prefix_length(n, version) for n in sizes)
    n_positions = cfg.get("n_positions", max_len + C_max + 8)
    assert n_positions >= max_len + C_max + 1, "n_positions zu klein für Präfix + Gedanken"
    model = build_model(cfg["n_layer"], cfg["n_head"], cfg["n_embd"], n_positions=n_positions).to(device)
    print(f"Parameter: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))

    run_dir = os.path.join(cfg["save_path"], cfg["name"])
    os.makedirs(run_dir, exist_ok=True)
    ckpt_path = os.path.join(run_dir, "letzter.pt")
    first_step, stage, stage_start = 0, 0, 0
    if os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["opt"])
        first_step, stage, stage_start = ckpt["schritt"], ckpt.get("stufe", 0), ckpt.get("seit", 0)
        print(f"Fortsetzen ab Schritt {first_step}", flush=True)
    curriculum = Curriculum(cfg, stage, stage_start)
    warmup = cfg.get("warmup", 0)

    wandb_run = None
    if cfg.get("wandb", False):
        import wandb
        wandb_run = wandb.init(project=cfg["wandb_project"], name=cfg["name"], config=cfg, resume="allow",
                               id=cfg["name"])

    csv_path = os.path.join(run_dir, "verlauf.csv")
    model.train()
    t0, loss_sum, acc_sum, n_logged = time.time(), 0.0, 0.0, 0
    for step in range(first_step, cfg["schritte"]):
        # Batch: stage (maze size, max distance) from the curriculum
        n, d_max, _ = curriculum.sample_stage(rng)
        is_current = (n, d_max) == curriculum.stages[curriculum.stage][:2]
        C = curriculum.C                                     # thoughts of the current stage, for all batches
        if (n, d_max) not in pools:
            pools[(n, d_max)] = np.nonzero(train[n]["dist"] <= d_max)[0]
        idx = torch.from_numpy(rng.choice(pools[(n, d_max)], cfg["batch"]))
        ids, target, neg = (train[n][key][idx].to(device) for key in ("ids", "target", "neg"))

        if warmup:
            for group in optimizer.param_groups:
                group["lr"] = float(cfg["lr"]) * min(1.0, (step + 1) / warmup)

        # Forward with optional random position offset (v4)
        extra = int(cfg.get("antwort_token", True)) + (0 if cfg["modus"] == "ohne" else C)   # thoughts/pauses + [A]
        if cfg.get("pos_offset"):
            offset = int(rng.integers(0, n_positions - prefix_length(n, version) - extra + 1))
        else:
            offset = 0
        logits, _ = forward_pass(model, ids, cfg["modus"], C, offset=offset,
                                 with_answer_token=cfg.get("antwort_token", True))
        loss, accuracy = answer_loss(logits, target, neg, cfg["loss"])

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        accuracy = accuracy.item()
        curriculum.report(step + 1, accuracy, is_current)
        loss_sum += loss.item()
        acc_sum += accuracy
        n_logged += 1

        if (step + 1) % cfg["log_alle"] == 0:
            seconds = (time.time() - t0) / n_logged
            stage_n, stage_d, stage_C = curriculum.stages[curriculum.stage]
            print(f"Schritt {step + 1}  Stufe {stage_n}x{stage_n} d<={stage_d} C={stage_C}  "
                  f"Loss {loss_sum / n_logged:.4f}  Train-Acc {acc_sum / n_logged:.3f}  {seconds:.3f} s/Schritt",
                  flush=True)
            if wandb_run:
                wandb_run.log({"train/loss": loss_sum / n_logged, "train/acc": acc_sum / n_logged,
                               "train/stufe": curriculum.stage, "train/sek_pro_schritt": seconds}, step=step + 1)
            t0, loss_sum, acc_sum, n_logged = time.time(), 0.0, 0.0, 0

        if (step + 1) % cfg["eval_alle"] == 0 or step + 1 == cfg["schritte"]:
            row = {"schritt": step + 1, "stufe": curriculum.stage, "gedanken": curriculum.C}
            for val_n in sizes:
                result = evaluate(model, val[val_n], cfg, device, curriculum.C)
                per_dist = " ".join(f"{key}:{v:.2f}" for key, v in result.items() if key != "acc")
                print(f"== Eval {val_n}x{val_n} Schritt {step + 1} C={curriculum.C}: Acc {result['acc']:.3f} | "
                      f"{per_dist}", flush=True)
                row.update({f"{val_n}x{val_n}_{key}": v for key, v in result.items()})
            if wandb_run:
                wandb_run.log({f"val/{key}": v for key, v in row.items() if key not in ("schritt",)}, step=step + 1)

            is_new = not os.path.exists(csv_path)
            with open(csv_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                if is_new:
                    writer.writeheader()
                writer.writerow(row)

            torch.save({"model": model.state_dict(), "opt": optimizer.state_dict(), "schritt": step + 1,
                        "cfg": cfg, "stufe": curriculum.stage, "seit": curriculum.stage_start,
                        "gedanken": curriculum.C}, ckpt_path)

    if wandb_run:
        wandb_run.finish()


if __name__ == "__main__":
    main()
