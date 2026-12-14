"""
Training Labyrinth-Aufgabe (b). Loss nur auf dem Antwort-Token, keine Lösungswege.

Start (aus dem Ordner labyrinth/):
    python train.py configs/smoke.yaml
Lauf wird fortgesetzt, wenn im Lauf-Ordner schon ein letzter.pt liegt.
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
    """Stufen [2, 4, 6, 8]: nächste Stufe, sobald die Train-Acc der letzten `fenster` Schritte >= `schwelle`
    ist (frühestens nach `min_schritte`), spätestens aber nach `max_schritte` auf der Stufe."""

    def __init__(self, cfg, stufe=0, seit=0):
        self.stufen = cfg["curriculum_stufen"]
        self.schwelle, self.fenster = cfg["stufe_schwelle"], cfg["stufe_fenster"]
        self.min_s, self.max_s = cfg["stufe_min_schritte"], cfg["stufe_max_schritte"]
        self.stufe, self.seit, self.accs = stufe, seit, []

    @property
    def dmax(self):
        return self.stufen[self.stufe]

    def schritt(self, schritt, acc):
        self.accs = (self.accs + [acc])[-self.fenster:]
        dauer = schritt - self.seit
        if self.stufe + 1 < len(self.stufen) and dauer >= self.min_s:
            gut = len(self.accs) == self.fenster and np.mean(self.accs) >= self.schwelle
            if gut or dauer >= self.max_s:
                grund = "Schwelle erreicht" if gut else "Höchstdauer"
                self.stufe, self.seit, self.accs = self.stufe + 1, schritt, []
                print(f"### Schritt {schritt}: nächste Stufe d_max {self.dmax} ({grund})", flush=True)


def aktuelles_dmax(schritt, plan):
    """plan = [[ab_schritt, d_max], ...] -> größte erlaubte Entfernung bei diesem Schritt"""
    d = plan[0][1]
    for ab, dm in plan:
        if schritt >= ab:
            d = dm
    return d


@torch.no_grad()
def auswerten(model, daten, cfg, dev, bs=256):
    model.eval()
    n_bsp = len(daten["dist"])
    richtig = np.zeros(n_bsp, dtype=bool)   # Argmax == Ziel (streng)
    wahl = np.zeros(n_bsp, dtype=bool)      # Ziel-Logit > Gegenziel-Logit (Zweierwahl)
    for s in range(0, n_bsp, bs):
        ids = torch.from_numpy(daten["ids"][s:s + bs].astype(np.int64)).to(dev)
        tgt = torch.from_numpy(daten["target"][s:s + bs]).to(dev)
        neg = torch.from_numpy(daten["neg"][s:s + bs]).to(dev)
        logits, _ = vorwaerts(model, ids, cfg["modus"], cfg["gedanken"])
        richtig[s:s + bs] = (logits.argmax(-1) == tgt).cpu().numpy()
        wahl[s:s + bs] = (logits.gather(1, tgt[:, None]) > logits.gather(1, neg[:, None])).squeeze(1).cpu().numpy()
    model.train()
    erg = {"acc": float(richtig.mean()), "wahl": float(wahl.mean())}
    for d in np.unique(daten["dist"]):
        erg[f"acc_d{d}"] = float(richtig[daten["dist"] == d].mean())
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

    # Daten (Trainingsdaten hängen nur von daten_seed ab, Validierung immer fest)
    n = cfg["n"]
    train = lade(n, cfg["train_anzahl"], 1, cfg["d_train_max"], seed=cfg["daten_seed"])
    val = lade(n, cfg["val_anzahl"], 1, cfg["d_test_max"], seed=123456)
    train_ids = torch.from_numpy(train["ids"].astype(np.int64))
    train_tgt = torch.from_numpy(train["target"])
    pools = {}  # d_max -> Indizes der Beispiele mit Entfernung <= d_max

    model = baue_modell(cfg["n_layer"], cfg["n_head"], cfg["n_embd"],
                        n_positions=praefix_laenge(n) + cfg["gedanken"] + 8).to(dev)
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
        start = ck["schritt"]
        stufe, seit = ck.get("stufe", 0), ck.get("seit", 0)
        print(f"Fortsetzen ab Schritt {start}", flush=True)
    cur = Curriculum(cfg, stufe, seit) if "curriculum_stufen" in cfg else None
    warmup = cfg.get("warmup", 0)

    wb = None
    if cfg.get("wandb", False):
        import wandb
        wb = wandb.init(project=cfg["wandb_project"], name=cfg["name"], config=cfg, resume="allow", id=cfg["name"])

    csv_pfad = os.path.join(ordner, "verlauf.csv")
    model.train()
    t0, loss_summe, acc_summe, k = time.time(), 0.0, 0.0, 0
    for schritt in range(start, cfg["schritte"]):
        dm = cur.dmax if cur else aktuelles_dmax(schritt, cfg["curriculum"])
        if warmup:  # Lernrate in den ersten `warmup` Schritten linear hochfahren
            for g in opt.param_groups:
                g["lr"] = float(cfg["lr"]) * min(1.0, (schritt + 1) / warmup)
        if dm not in pools:
            pools[dm] = np.nonzero(train["dist"] <= dm)[0]
        idx = torch.from_numpy(rng.choice(pools[dm], cfg["batch"]))
        ids, tgt = train_ids[idx].to(dev), train_tgt[idx].to(dev)

        logits, _ = vorwaerts(model, ids, cfg["modus"], cfg["gedanken"])
        loss = F.cross_entropy(logits, tgt)   # Loss NUR auf dem Antwort-Token
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        batch_acc = (logits.argmax(-1) == tgt).float().mean().item()
        loss_summe += loss.item()
        acc_summe += batch_acc
        if cur:
            cur.schritt(schritt + 1, batch_acc)
        k += 1

        if (schritt + 1) % cfg["log_alle"] == 0:
            sek = (time.time() - t0) / k
            print(f"Schritt {schritt + 1}  d_max {dm}  Loss {loss_summe / k:.4f}  "
                  f"Train-Acc {acc_summe / k:.3f}  {sek:.3f} s/Schritt", flush=True)
            if wb:
                wb.log({"train/loss": loss_summe / k, "train/acc": acc_summe / k,
                        "train/d_max": dm, "train/sek_pro_schritt": sek}, step=schritt + 1)
            t0, loss_summe, acc_summe, k = time.time(), 0.0, 0.0, 0

        if (schritt + 1) % cfg["eval_alle"] == 0 or schritt + 1 == cfg["schritte"]:
            erg = auswerten(model, val, cfg, dev)
            proD = "  ".join(f"d{key[5:]}:{v:.2f}" for key, v in erg.items() if key.startswith("acc_d"))
            print(f"== Eval Schritt {schritt + 1}: Acc {erg['acc']:.3f}  Wahl {erg['wahl']:.3f}  |  {proD}", flush=True)
            if wb:
                wb.log({f"val/{k_}": v for k_, v in erg.items()}, step=schritt + 1)
            neu = not os.path.exists(csv_pfad)
            with open(csv_pfad, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["schritt", "d_max"] + list(erg.keys()))
                if neu:
                    w.writeheader()
                w.writerow({"schritt": schritt + 1, "d_max": dm, **erg})
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                        "schritt": schritt + 1, "cfg": cfg,
                        "stufe": cur.stufe if cur else 0, "seit": cur.seit if cur else 0}, ckpt_pfad)

    if wb:
        wb.finish()


if __name__ == "__main__":
    main()
