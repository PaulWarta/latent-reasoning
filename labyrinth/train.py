"""
Training Labyrinth-Aufgabe (b), Version 4 (= v3 + zufällige Feldnamen + zufälliger Positions-Offset). Loss nur auf der Antwort, keine Lösungswege.

Neu gegenüber v2:
  - Curriculum über Größe UND Entfernung: Stufen [n, d_max], z. B. erst 4x4 mit d<=2, ... , zuletzt 6x6 mit d<=8.
    Nächste Stufe, wenn die Train-Acc über `stufe_fenster` Schritte >= `stufe_schwelle` (spätestens nach
    `stufe_max_schritte`). Ein Anteil `alt_anteil` der Batches kommt aus früheren Stufen (nichts vergessen).
    Ein Batch hat immer nur eine Labyrinthgröße (gleich lange Folgen, kein Padding).
  - Loss "zwei": Softmax nur über die beiden Ziele (Ziel vs. Gegen-Ziel), nicht über alle 72 Tokens.
  - Daten v3: beide Bereiche fast gleich groß (siehe daten.py).
  - v4: Daten mit zufälligen Feldnamen (`daten_version: 4`); `pos_offset: true` verschiebt jede Trainings-Batch
    an eine zufällige Startposition (0 .. n_positions - Folgenlänge). Ausgewertet wird immer bei Offset 0.
  - v5: `daten_version: 5`, eine Position pro Kante (Summen-Embedding, siehe daten.py / modell.einbetten).
  - `antwort_token: false`: kein [A], Antwort an der letzten Position (siehe modell.vorwaerts, mit_a).
  - Gedanken-Curriculum: Stufen dürfen eine dritte Zahl haben, [n, d_max, C] = Anzahl Gedanken/Pausen in dieser Stufe
    (wie im Coconut-Paper wächst C stufenweise, aber ohne Sprachschritte). Alle Batches, auch die aus früheren
    Stufen, laufen mit dem C der AKTUELLEN Stufe. Ohne dritte Zahl gilt `gedanken` aus der Config.

Start (aus labyrinth/):   python train.py configs/coconut_v3.yaml
Wird fortgesetzt, wenn im Lauf-Ordner ein letzter.pt liegt.
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from daten import lade, praefix_laenge
from modell import baue_modell, vorwaerts


def geraet():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class Curriculum:
    def __init__(self, cfg, stufe=0, seit=0):
        # Stufe = (n, d_max, C); fehlt C, gilt cfg["gedanken"]
        self.stufen = [tuple(s) if len(s) == 3 else (s[0], s[1], cfg["gedanken"]) for s in cfg["curriculum_stufen"]]
        self.schwelle, self.fenster = cfg["stufe_schwelle"], cfg["stufe_fenster"]
        self.min_s, self.max_s = cfg["stufe_min_schritte"], cfg["stufe_max_schritte"]
        self.alt = cfg.get("alt_anteil", 0.0)
        self.stufe, self.seit, self.accs = stufe, seit, []

    def ziehe(self, rng):
        """Welche Stufe liefert diesen Batch? Meist die aktuelle, mit Wahrscheinlichkeit alt_anteil eine frühere."""
        if self.stufe > 0 and rng.random() < self.alt:
            return self.stufen[rng.integers(0, self.stufe)]
        return self.stufen[self.stufe]

    def melde(self, schritt, acc, war_aktuell):
        if not war_aktuell:
            return
        self.accs = (self.accs + [acc])[-self.fenster:]
        dauer = schritt - self.seit
        if self.stufe + 1 < len(self.stufen) and dauer >= self.min_s:
            gut = len(self.accs) == self.fenster and np.mean(self.accs) >= self.schwelle
            if gut or dauer >= self.max_s:
                grund = "Schwelle erreicht" if gut else "Höchstdauer"
                self.stufe, self.seit, self.accs = self.stufe + 1, schritt, []
                n, dm, C = self.stufen[self.stufe]
                print(f"### Schritt {schritt}: nächste Stufe {n}x{n}, d_max {dm}, Gedanken {C} ({grund})", flush=True)

    @property
    def C(self):
        return self.stufen[self.stufe][2]


def antwort_loss(logits, tgt, neg, art):
    """Rückgabe: Loss, Anteil richtig (Ziel-Logit > Gegenziel-Logit)"""
    zwei = torch.stack([logits.gather(1, tgt[:, None]).squeeze(1),
                        logits.gather(1, neg[:, None]).squeeze(1)], dim=1)   # (B, 2): Spalte 0 = richtig
    acc = (zwei[:, 0] > zwei[:, 1]).float().mean()
    if art == "zwei":
        loss = F.cross_entropy(zwei, torch.zeros_like(tgt))
    else:
        loss = F.cross_entropy(logits, tgt)
    return loss, acc


@torch.no_grad()
def auswerten(model, daten, cfg, dev, C, bs=256):
    model.eval()
    m = len(daten["dist"])
    richtig = np.zeros(m, dtype=bool)
    for s in range(0, m, bs):
        ids = torch.from_numpy(daten["ids"][s:s + bs].astype(np.int64)).to(dev)
        tgt = torch.from_numpy(daten["target"][s:s + bs]).to(dev)
        neg = torch.from_numpy(daten["neg"][s:s + bs]).to(dev)
        logits, _ = vorwaerts(model, ids, cfg["modus"], C, mit_a=cfg.get("antwort_token", True))
        richtig[s:s + bs] = (logits.gather(1, tgt[:, None]) > logits.gather(1, neg[:, None])).squeeze(1).cpu().numpy()
    model.train()
    erg = {"acc": float(richtig.mean())}
    for d in np.unique(daten["dist"]):
        erg[f"d{d}"] = float(richtig[daten["dist"] == d].mean())
    return erg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    cfg = yaml.safe_load(open(p.parse_args().config))
    print("Config:", cfg, flush=True)

    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    dev = geraet()
    print("Gerät:", dev, flush=True)

    # Daten pro Größe: Training (hängt nur von daten_seed ab) und feste Validierung
    groessen = sorted({s[0] for s in cfg["curriculum_stufen"]})
    C_max = max([s[2] for s in cfg["curriculum_stufen"] if len(s) == 3] + [cfg["gedanken"]])
    version = cfg.get("daten_version", 3)
    train, val = {}, {}
    for n in groessen:
        g = cfg["groessen"][n]
        t = lade(n, g["train_anzahl"], 1, g["d_train_max"], seed=cfg["daten_seed"], version=version)
        train[n] = {"ids": torch.from_numpy(t["ids"].astype(np.int64)), "target": torch.from_numpy(t["target"]),
                    "neg": torch.from_numpy(t["neg"]), "dist": t["dist"]}
        val[n] = lade(n, cfg["val_anzahl"], 1, g["d_test_max"], seed=123456, version=version)
    pools = {}  # (n, d_max) -> Indizes

    max_len = max(praefix_laenge(n, version) for n in groessen)
    n_pos = cfg.get("n_positions", max_len + C_max + 8)
    assert n_pos >= max_len + C_max + 1, "n_positions zu klein für Präfix + Gedanken"
    model = baue_modell(cfg["n_layer"], cfg["n_head"], cfg["n_embd"], n_positions=n_pos).to(dev)
    print(f"Parameter: {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))

    ordner = os.path.join(cfg["save_path"], cfg["name"])
    os.makedirs(ordner, exist_ok=True)
    ckpt_pfad = os.path.join(ordner, "letzter.pt")
    start, stufe, seit = 0, 0, 0
    if os.path.exists(ckpt_pfad):
        ck = torch.load(ckpt_pfad, map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start, stufe, seit = ck["schritt"], ck.get("stufe", 0), ck.get("seit", 0)
        print(f"Fortsetzen ab Schritt {start}", flush=True)
    cur = Curriculum(cfg, stufe, seit)
    warmup = cfg.get("warmup", 0)

    wb = None
    if cfg.get("wandb", False):
        import wandb
        wb = wandb.init(project=cfg["wandb_project"], name=cfg["name"], config=cfg, resume="allow", id=cfg["name"])

    csv_pfad = os.path.join(ordner, "verlauf.csv")
    model.train()
    t0, loss_summe, acc_summe, k = time.time(), 0.0, 0.0, 0
    for schritt in range(start, cfg["schritte"]):
        n, dm, _ = cur.ziehe(rng)
        aktuell = (n, dm) == cur.stufen[cur.stufe][:2]
        C = cur.C                                            # Gedanken der aktuellen Stufe, für alle Batches
        if (n, dm) not in pools:
            pools[(n, dm)] = np.nonzero(train[n]["dist"] <= dm)[0]
        idx = torch.from_numpy(rng.choice(pools[(n, dm)], cfg["batch"]))
        ids, tgt, neg = (train[n][x][idx].to(dev) for x in ("ids", "target", "neg"))

        if warmup:
            for g in opt.param_groups:
                g["lr"] = float(cfg["lr"]) * min(1.0, (schritt + 1) / warmup)

        extra = int(cfg.get("antwort_token", True)) + (0 if cfg["modus"] == "ohne" else C)  # Gedanken/Pausen + [A]
        off = int(rng.integers(0, n_pos - praefix_laenge(n, version) - extra + 1)) if cfg.get("pos_offset") else 0
        logits, _ = vorwaerts(model, ids, cfg["modus"], C, offset=off,
                              mit_a=cfg.get("antwort_token", True))
        loss, acc = antwort_loss(logits, tgt, neg, cfg["loss"])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        acc = acc.item()
        cur.melde(schritt + 1, acc, aktuell)
        loss_summe += loss.item()
        acc_summe += acc
        k += 1

        if (schritt + 1) % cfg["log_alle"] == 0:
            sek = (time.time() - t0) / k
            sn, sd, sC = cur.stufen[cur.stufe]
            print(f"Schritt {schritt + 1}  Stufe {sn}x{sn} d<={sd} C={sC}  Loss {loss_summe / k:.4f}  "
                  f"Train-Acc {acc_summe / k:.3f}  {sek:.3f} s/Schritt", flush=True)
            if wb:
                wb.log({"train/loss": loss_summe / k, "train/acc": acc_summe / k, "train/stufe": cur.stufe,
                        "train/sek_pro_schritt": sek}, step=schritt + 1)
            t0, loss_summe, acc_summe, k = time.time(), 0.0, 0.0, 0

        if (schritt + 1) % cfg["eval_alle"] == 0 or schritt + 1 == cfg["schritte"]:
            zeile = {"schritt": schritt + 1, "stufe": cur.stufe, "gedanken": cur.C}
            for vn in groessen:
                erg = auswerten(model, val[vn], cfg, dev, cur.C)
                proD = " ".join(f"{key}:{v:.2f}" for key, v in erg.items() if key != "acc")
                print(f"== Eval {vn}x{vn} Schritt {schritt + 1} C={cur.C}: Acc {erg['acc']:.3f} | {proD}", flush=True)
                zeile.update({f"{vn}x{vn}_{key}": v for key, v in erg.items()})
            if wb:
                wb.log({f"val/{key}": v for key, v in zeile.items() if key not in ("schritt",)}, step=schritt + 1)
            neu = not os.path.exists(csv_pfad)
            with open(csv_pfad, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(zeile.keys()))
                if neu:
                    w.writeheader()
                w.writerow(zeile)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "schritt": schritt + 1,
                        "cfg": cfg, "stufe": cur.stufe, "seit": cur.seit,
                        "gedanken": cur.C}, ckpt_pfad)

    if wb:
        wb.finish()


if __name__ == "__main__":
    main()
