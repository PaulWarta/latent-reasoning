"""
Training v6 (Raster-Eingabe, Ziel = erreichbare Felder). Siehe raster.py und modell_raster.py.

Loss: BCE pro Feld ("vom Start erreichbar?") an der letzten Position.
  `anytime: true` -> zusätzlich an jeder Position hinter dem Raster (Q und jeder Gedanke), gemittelt.
Gedanken-Curriculum: `stufen: [[C, dauer], ...]` = C Gedanken für `dauer` Schritte; die letzte Stufe läuft bis zum Ende.
Auswertung pro Feld, gruppiert nach BFS-Entfernung zu S (e1, e2, ...), unerreichbare Felder (un),
  bal = Mittel aus erreichbar/unerreichbar, exakt = ganze Menge richtig, zx = alte Z/X-Frage (Score Z > Score X).

Start (aus labyrinth/):  python train_raster.py configs/v6/r4_coconut_v6.yaml   (setzt am letzter.pt fort)
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from modell_raster import RasterModell
from raster import lade
from train import geraet

GRUPPEN = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 99)]   # Entfernungs-Gruppen für die Auswertung
# Raster ab 16x16 (Wege bis ~120): ferne Felder feiner aufteilen. Kleinere Raster unverändert (alte verlauf.csv).
GRUPPEN_GROSS = [(1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 999)]


def C_bei(stufen, schritt):
    s = 0
    for C, dauer in stufen[:-1]:
        s += dauer
        if schritt < s:
            return C
    return stufen[-1][0]


def zu_torch(d, dev, idx=None):
    sel = (lambda a: a[idx]) if idx is not None else (lambda a: a)
    return (torch.from_numpy(sel(d["wand"]).astype(np.int64)).to(dev),
            torch.from_numpy(sel(d["start"]).astype(np.int64)).to(dev),
            torch.from_numpy(sel(d["dist_feld"]).astype(np.int64)).to(dev))


def ziele_torch(d, dev, idx=None):
    """(B, 2): lokale Feld-Indizes von Z (Spalte 0, erreichbar) und X (Spalte 1, nicht erreichbar)"""
    sel = (lambda a: a[idx]) if idx is not None else (lambda a: a)
    return torch.from_numpy(np.stack([sel(d["ziel"]), sel(d["gegen"])], 1).astype(np.int64)).to(dev)


@torch.no_grad()
def vorhersagen(model, daten, n, modus, C, dev, bs=500, stoerung=None, ziele=False):
    """Logits an allen Positionen hinter dem Raster: (N, C+1, n*n), auf der CPU.
    ziele=True: Z und X werden im Raster markiert (v6z)."""
    model.eval()
    teile = []
    for s in range(0, len(daten["start"]), bs):
        wand, start, _ = zu_torch(daten, dev, slice(s, s + bs))
        zg = ziele_torch(daten, dev, slice(s, s + bs)) if ziele else None
        lg, _ = model(wand, start, n, modus, C, stoerung=stoerung, ziele=zg)
        teile.append(lg.float().cpu())
    model.train()
    return torch.cat(teile)


def kennzahlen(lg, daten):
    """lg: (N, n*n) Logits einer Position"""
    dist = torch.from_numpy(daten["dist_feld"].astype(np.int64))
    erreich = dist >= 0
    richtig = (lg > 0) == erreich
    erg = {"bal": 0.5 * (richtig[erreich].float().mean() + richtig[~erreich].float().mean()).item(),
           "exakt": richtig.all(1).float().mean().item()}
    zi, ge = torch.from_numpy(daten["ziel"]), torch.from_numpy(daten["gegen"])
    erg["zx"] = (lg.gather(1, zi[:, None]) > lg.gather(1, ge[:, None])).float().mean().item()
    erg["un"] = richtig[~erreich].float().mean().item()
    for a, b in (GRUPPEN_GROSS if dist.shape[1] > 144 else GRUPPEN):
        m = (dist >= a) & (dist <= b)
        if m.any():
            erg[f"e{a}" if a == b else f"e{a}-{b}"] = richtig[m].float().mean().item()
    return erg


def richtung(lg, daten, n):
    """Gerichtetheit (v6z): Liest der Gedanke bevorzugt den Weg S->Z aus statt Seitenäste gleicher Entfernung?
    lg: (N, n*n) Logits einer Position. Gruppen (S, Z, X selbst ausgenommen):
      weg      erreichbare Felder auf dem (eindeutigen) Weg S->Z
      abseits  erreichbare Felder NICHT auf dem Weg, gewichtet auf dieselbe Entfernungs-Verteilung wie 'weg'
      fern     erreichbar, weiter von S entfernt als Z
      un       unerreichbar (ohne X)
    Gerichtete Suche: weg > abseits (ungerichtete BFS: weg = abseits)."""
    if "dist_z" not in daten:                      # Entfernung zu Z, einmal berechnen und im dict merken
        from raster import dist_von
        daten["dist_z"] = np.stack([dist_von(w, n, z) for w, z in zip(daten["wand"], daten["ziel"])])
    dS = torch.from_numpy(daten["dist_feld"].astype(np.int64))
    dZ = torch.from_numpy(daten["dist_z"])
    D = torch.from_numpy(daten["dist"].astype(np.int64))[:, None]
    richtig = (lg > 0) == (dS >= 0)
    weg = (dS > 0) & (dZ > 0) & (dS + dZ == D)
    abseits = (dS > 0) & (dZ > 0) & ~weg
    nX = torch.ones_like(dS, dtype=torch.bool)
    nX[torch.arange(len(nX)), torch.from_numpy(daten["gegen"].astype(np.int64))] = False
    erg = {"weg": richtig[weg].float().mean().item()}
    zaehl, summe = 0.0, 0.0
    for d in range(1, int(D.max()) + 1):
        w, a = weg & (dS == d), abseits & (dS == d)
        if w.any() and a.any():
            zaehl += w.sum().item()
            summe += w.sum().item() * richtig[a].float().mean().item()
    erg["abseits"] = summe / zaehl
    erg["fern"] = richtig[(dS > D) & (dZ > 0)].float().mean().item()
    erg["un_ohneX"] = richtig[(dS < 0) & nX].float().mean().item()
    # Suche auch von Z aus (bidirektional)? erreichbare Felder nah an Z (dZ 1..3) vs. Felder gleicher S-Entfernung,
    # die weiter von Z weg sind (dZ > 3), gewichtet auf dieselbe dS-Verteilung
    nah, weit = (dS > 0) & (dZ > 0) & (dZ <= 3), (dS > 0) & (dZ > 3)
    erg["nahZ"] = richtig[nah].float().mean().item()
    zaehl, summe = 0.0, 0.0
    for d in range(1, int(dS.max()) + 1):
        w, a = nah & (dS == d), weit & (dS == d)
        if w.any() and a.any():
            zaehl += w.sum().item()
            summe += w.sum().item() * richtig[a].float().mean().item()
    erg["weitZ"] = summe / max(zaehl, 1)
    return erg


def stopp_verteilung(halt_logits):
    """Ponder (PonderNet, Banino et al. 2021): lambda_k = P(stopp an Position k | bis dahin nicht gestoppt).
    p_k = lambda_k * prod_{j<k}(1 - lambda_j); die letzte Position bekommt die ganze Restmasse (Obergrenze).
    halt_logits (B, K) -> p (B, K), Zeilensumme 1. Position k = Antwort nach k Gedanken (k = 0: Q)."""
    lam = torch.sigmoid(halt_logits.float())
    noch = torch.cumprod(torch.cat([torch.ones_like(lam[:, :1]), 1 - lam[:, :-1]], 1), 1)
    p = lam * noch
    return torch.cat([p[:, :-1], noch[:, -1:]], 1)


@torch.no_grad()
def ponder_auswertung(model, daten, n, C, dev, bs=500):
    """Pro Labyrinth: Stopp an der ersten Position, an der die kumulierte Stopp-Wahrscheinlichkeit >= 0,5 ist
    (Median der Stopp-Verteilung). Rückgabe: Logits an dieser Position (N, n*n), Stopp-Position (N,),
    erwartete Gedankenzahl (N,), Logits an allen Positionen (N, C+1, n*n)."""
    model.eval()
    lgs, ps = [], []
    for s in range(0, len(daten["start"]), bs):
        wand, start, _ = zu_torch(daten, dev, slice(s, s + bs))
        lg, _ = model(wand, start, n, "coconut", C)
        lgs.append(lg.float().cpu())
        ps.append(stopp_verteilung(model.halt(model.letzte_h)).cpu())
    model.train()
    lg, p = torch.cat(lgs), torch.cat(ps)
    stopp = (p.cumsum(1) >= 0.5).float().argmax(1)
    erwartet = (p * torch.arange(p.shape[1])).sum(1)
    return lg[torch.arange(len(lg)), stopp], stopp, erwartet, lg


def main():
    p = argparse.ArgumentParser()
    p.add_argument("config")
    cfg = yaml.safe_load(open(p.parse_args().config))
    print("Config:", cfg, flush=True)
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    dev = geraet()
    n, modus = cfg["n"], cfg["modus"]
    stufen = cfg["stufen"] if modus != "ohne" else [[0, 1]]

    d_min = cfg.get("d_min", 1)                   # BFS-Entfernung S->Z liegt in [d_min, d_max]
    variabel = cfg.get("variabel", False)        # erreichbare Menge 4..60 Felder statt ~Hälfte (leicht und schwer)
    # Verallgemeinerung A: `labyrinth_n` < n -> Labyrinth dieser Größe an zufälliger Stelle im n x n Raster (Rest zu)
    lab_n = cfg.get("labyrinth_n", n)
    t = lade(lab_n, cfg["train_anzahl"], d_min, cfg["d_max"], seed=cfg["daten_seed"], variabel=variabel, rahmen=n)
    # Verallgemeinerung B: `max_menge` -> nur Labyrinthe mit höchstens so vielen erreichbaren Feldern trainieren
    if cfg.get("max_menge"):
        behalten = (t["dist_feld"] >= 0).sum(1) <= int(cfg["max_menge"])
        t = {k: v[behalten] for k, v in t.items()}
        print(f"max_menge {cfg['max_menge']}: {behalten.sum()} von {len(behalten)} Labyrinthen behalten", flush=True)
    train = {k: torch.from_numpy(v.astype(np.int64)) for k, v in t.items()
             if k in ("wand", "start", "dist_feld", "ziel", "gegen")}
    # v6z: `ziele: true` = Z und X im Raster markiert. `ziel_loss`: "zx" = Loss nur "Z erreichbar, X nicht",
    # "menge" = voller Loss über alle Felder. Standard: zx bei Markierung (wie z8/z8s), sonst menge.
    markiert = cfg.get("ziele", False)
    zx_loss = cfg.get("ziel_loss", "zx" if markiert else "menge") == "zx"
    mit_zielen = markiert or zx_loss              # Z/X-Auswertung (richtung) ausgeben
    print(f"Ziele markiert: {markiert}, Loss: {'nur Z/X' if zx_loss else 'ganze Menge'}", flush=True)
    val = lade(lab_n, cfg["val_anzahl"], d_min, cfg["d_max"], seed=123456, variabel=variabel, rahmen=n)
    # Ponder: Modell wählt selbst, nach wie vielen Gedanken es antwortet (0..C, C = Obergrenze aus `stufen`).
    # Loss = sum_k p_k * BCE_k  +  ponder_preis * E[Zahl der Gedanken]. Bewertet wird also nur die Antwort dort,
    # wo das Modell (mit Wahrscheinlichkeit p_k) stoppt; jeder Gedanke kostet einen kleinen Preis.
    ponder, preis = cfg.get("ponder", False), float(cfg.get("ponder_preis", 0.0))
    N = len(train["start"])
    print(f"Daten: {N} Train, {len(val['start'])} Val, Anteil erreichbar {(t['dist_feld'] >= 0).mean():.2f}", flush=True)

    model = RasterModell(cfg["n_layer"], cfg["n_head"], cfg["n_embd"], n_max=cfg.get("n_max", 8)).to(dev)
    model.uhr.fill_(bool(cfg.get("uhr", True)))   # false: alle Gedanken mit demselben Schritt-Embedding
    print(f"Parameter: {sum(q.numel() for q in model.parameters()) / 1e6:.1f} M, Gerät {dev}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))

    ordner = os.path.join(cfg["save_path"], cfg["name"])
    os.makedirs(ordner, exist_ok=True)
    ckpt_pfad, csv_pfad = os.path.join(ordner, "letzter.pt"), os.path.join(ordner, "verlauf.csv")
    start = 0
    if os.path.exists(ckpt_pfad):
        ck = torch.load(ckpt_pfad, map_location="cpu")
        model.load_state_dict(ck["model"], strict=False)   # strict=False: Checkpoints vor dem ziel-Parameter
        opt.load_state_dict(ck["opt"])
        start = ck["schritt"]
        print(f"Fortsetzen ab Schritt {start}", flush=True)
    elif cfg.get("init_von"):                     # Weitertrainieren von einem anderen Lauf (neuer Optimizer)
        ck = torch.load(cfg["init_von"], map_location="cpu", weights_only=False)
        fehlt = model.load_state_dict(ck["model"], strict=False)
        print(f"Init von {cfg['init_von']} (Schritt {ck['schritt']}), neu: {fehlt.missing_keys}", flush=True)
    model.uhr.fill_(bool(cfg.get("uhr", True)))   # nach dem Laden: Config entscheidet, nicht der Checkpoint

    wb = None
    if cfg.get("wandb", True):                    # Standard an (Vorgabe Professor); ohne Login: WANDB_MODE=offline, später wandb sync
        try:
            import wandb
            os.environ.setdefault("WANDB_MODE", "offline")
            wb = wandb.init(project=cfg.get("wandb_project", "latent-reasoning-labyrinth"), name=cfg["name"],
                            id=cfg["name"], resume="allow", config=cfg, dir=ordner)
        except Exception as e:                    # Logging darf das Training nie abbrechen
            print(f"wandb nicht verfügbar: {e}", flush=True)
            wb = None

    t0, summen, k, C_alt = time.time(), np.zeros(4), 0, None
    for schritt in range(start, cfg["schritte"]):
        C = C_bei(stufen, schritt)
        if C != C_alt:
            print(f"### Schritt {schritt}: {C} Gedanken", flush=True)
            C_alt = C
        idx = torch.from_numpy(rng.integers(0, N, cfg["batch"]))
        wand, st, dist = (train[x][idx].to(dev) for x in ("wand", "start", "dist_feld"))
        y = (dist >= 0).float()
        for g in opt.param_groups:
            g["lr"] = float(cfg["lr"]) * min(1.0, (schritt + 1) / cfg.get("warmup", 1))

        zg = torch.stack([train["ziel"][idx], train["gegen"][idx]], 1).to(dev) if mit_zielen else None
        if modus == "cot":                        # Gold-Kette: Token k = Felder mit Entfernung <= hops*k
            grenzen = torch.arange(1, C + 2, device=dev) * int(cfg["cot_hops"])
            gold = ((dist.unsqueeze(1) >= 0) & (dist.unsqueeze(1) <= grenzen[None, :, None])).float()  # (B, C+1, R)
            lg, _ = model(wand, st, n, modus, C, mengen=gold[:, :C])
        else:
            lg, _ = model(wand, st, n, modus, C, ziele=zg if markiert else None)
        if zx_loss:                               # nur die beiden Felder Z und X: Z -> 1, X -> 0
            lg = lg.gather(2, zg.unsqueeze(1).expand(-1, lg.shape[1], -1))           # (B, K, 2)
            y = torch.tensor([1.0, 0.0], device=dev).expand(lg.shape[0], 2)
        if ponder:
            p_stopp = stopp_verteilung(model.halt(model.letzte_h))                                # (B, K)
            bce = F.binary_cross_entropy_with_logits(lg, y.unsqueeze(1).expand_as(lg), reduction="none").mean(2)
            gedanken_erw = (p_stopp * torch.arange(lg.shape[1], device=dev)).sum(1)
            loss = (p_stopp * bce).sum(1).mean() + preis * gedanken_erw.mean()
        elif modus == "cot":                      # normaler CoT-Loss: jedes Token der Kette wird vorhergesagt
            loss = F.binary_cross_entropy_with_logits(lg, gold)
        elif cfg.get("anytime", False):
            loss = F.binary_cross_entropy_with_logits(lg, y.unsqueeze(1).expand_as(lg))
        else:
            loss = F.binary_cross_entropy_with_logits(lg[:, -1], y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            r = (lg[:, -1] > 0) == (y > 0)
            summen += [loss.item(), r.float().mean().item(), r.all(1).float().mean().item(),
                       gedanken_erw.mean().item() if ponder else C]
        k += 1
        if (schritt + 1) % cfg["log_alle"] == 0:
            print(f"Schritt {schritt + 1}  C={C}  Loss {summen[0] / k:.4f}  Feld-Acc {summen[1] / k:.3f}  "
                  f"exakt {summen[2] / k:.3f}  Gedanken {summen[3] / k:.2f}  {(time.time() - t0) / k:.3f} s/Schritt",
                  flush=True)
            if wb:
                wb.log({"train/loss": summen[0] / k, "train/feld_acc": summen[1] / k, "train/exakt": summen[2] / k,
                        "train/gedanken": summen[3] / k, "train/lr": opt.param_groups[0]["lr"],
                        "train/s_pro_schritt": (time.time() - t0) / k}, step=schritt + 1)
            t0, summen, k = time.time(), np.zeros(4), 0

        if (schritt + 1) % cfg["eval_alle"] == 0 or schritt + 1 == cfg["schritte"]:
            if ponder:
                lg_val, stopp, erwartet, _ = ponder_auswertung(model, val, n, C, dev)
                erg = kennzahlen(lg_val, val)
                groesse = torch.from_numpy((val["dist_feld"] >= 0).sum(1))
                erg["gedanken"], erg["gedanken_erw"] = stopp.float().mean().item(), erwartet.mean().item()
                for a, b in [(1, 10), (11, 25), (26, 45), (46, 64)]:     # Stopp nach Größe der erreichbaren Menge
                    m_ = (groesse >= a) & (groesse <= b)
                    erg[f"g_{a}-{b}"] = stopp[m_].float().mean().item()
            else:
                lg_val = vorhersagen(model, val, n, modus, C, dev, ziele=markiert)[:, -1]
                erg = kennzahlen(lg_val, val)
            if mit_zielen:
                erg.update(richtung(lg_val, val, n))
            print(f"== Eval Schritt {schritt + 1} C={C}: " + " ".join(f"{a}:{b:.2f}" for a, b in erg.items()),
                  flush=True)
            zeile = {"schritt": schritt + 1, "gedanken": C, **erg}
            neu = not os.path.exists(csv_pfad)
            with open(csv_pfad, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(zeile.keys()))
                if neu:
                    w.writeheader()
                w.writerow(zeile)
            if wb:
                wb.log({f"val/{a}": b for a, b in zeile.items() if a != "schritt"}, step=schritt + 1)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "schritt": schritt + 1,
                        "cfg": cfg, "gedanken": C}, ckpt_pfad)
    if wb:
        wb.finish()


if __name__ == "__main__":
    main()
