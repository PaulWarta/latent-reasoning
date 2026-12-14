"""
Störungstest auf dem echten Coconut-Checkpoint (ProsQA, GPT-2, 6 kontinuierliche Gedanken; Dilgren & Wiegreffe 2026).
Gegenstück zu labyrinth/stoerung_raster.py: Werden die Gedanken benutzt? Wie viele braucht das Modell?

Eigene, schlanke Generierung (Batch 1, greedy, KV-Cache), semantisch wie coconut/coconut.py:
  Frage + <|start-latent|>  ->  Gedanke k = letzter Hidden State (nach ln_f) wird die nächste Eingabe (K-mal)
  ->  <|end-latent|>  ->  Antwort greedy bis <eos>.  Richtig, wenn Text nach "#" == Antwort (wie run_mac.py).
Varianten:
  normal              unverändert (Kontrolle: muss 98,0 % = 490/500 aus der Reproduktion ergeben)
  K=0..5              weniger Gedanken als trainiert
  null / rauschen / mittel / vertauscht   alle Gedanken ersetzt (rauschen: gleiche Norm; mittel: Mittel über alle
                      Fragen an derselben Position; vertauscht: Gedanken einer anderen Frage, gleiche Position)
  nur k vertauscht    nur Gedanke k ersetzt, die übrigen werden normal gerechnet

  cd coconut && python ../latent-reasoning/repro_coconut/stoerung_prosqa.py [--anzahl 500]
"""
import argparse
import csv
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

K_TRAIN = 6


@torch.no_grad()
def antworte(model, emb, frage_ids, start_id, end_id, eos_id, K, stoerung, max_neu=64):
    """Rückgabe: (Antworttext-Token-Liste, Liste der K Gedanken nach Störung)"""
    out = model(input_ids=torch.tensor([frage_ids + [start_id]], device=emb.weight.device),
                use_cache=True, output_hidden_states=True)
    past, h = out.past_key_values, out.hidden_states[-1][:, -1:]
    gedanken = []
    for k in range(K):
        h = stoerung(k, h)
        gedanken.append(h)
        out = model(inputs_embeds=h, past_key_values=past, use_cache=True, output_hidden_states=True)
        past, h = out.past_key_values, out.hidden_states[-1][:, -1:]
    out = model(inputs_embeds=emb(torch.tensor([[end_id]], device=h.device)), past_key_values=past, use_cache=True)
    tokens = []
    for _ in range(max_neu):
        t = int(out.logits[0, -1].argmax())
        if t == eos_id:
            break
        tokens.append(t)
        out = model(input_ids=torch.tensor([[t]], device=h.device), past_key_values=out.past_key_values, use_cache=True)
    return tokens, gedanken


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="checkpoints/prosqa-coconut/checkpoint_40")
    p.add_argument("--daten", default="data/prosqa_test.json")
    p.add_argument("--anzahl", type=int, default=500)
    p.add_argument("--out", default="../latent-reasoning/repro_coconut/stoerung_prosqa.csv")
    a = p.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)

    tok = AutoTokenizer.from_pretrained("openai-community/gpt2")
    for t in ["<|start-latent|>", "<|end-latent|>", "<|latent|>"]:
        tok.add_tokens(t)
    start_id, end_id = tok.convert_tokens_to_ids("<|start-latent|>"), tok.convert_tokens_to_ids("<|end-latent|>")
    model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2")
    model.resize_token_embeddings(len(tok))
    sd = torch.load(a.ckpt, map_location="cpu")
    sd = {k.removeprefix("base_causallm."): v for k, v in sd.items() if k.startswith("base_causallm.")}
    print(model.load_state_dict(sd, strict=False))
    model.to(dev).eval()
    emb = model.get_input_embeddings()

    daten = json.load(open(a.daten))[: a.anzahl]
    fragen = [tok.encode(d["question"] + "\n", add_special_tokens=True) for d in daten]
    richtig_text = [d["answer"] for d in daten]

    def lauf(name, K, stoerung):
        cor, alle_g = 0, []
        for i, f in enumerate(fragen):
            toks, g = antworte(model, emb, f, start_id, end_id, tok.eos_token_id, K, lambda k, h: stoerung(i, k, h))
            text = tok.decode(toks, skip_special_tokens=True)
            cor += text.split("#")[-1].replace(",", "").strip() == richtig_text[i]
            alle_g.append(g)
        print(f"{name:22s} {cor}/{len(fragen)} = {cor / len(fragen):.3f}", flush=True)
        return cor / len(fragen), alle_g

    ergebnisse = []
    acc, normal_g = lauf("normal (6 Gedanken)", K_TRAIN, lambda i, k, h: h)
    ergebnisse.append(("normal", K_TRAIN, acc))
    G = torch.stack([torch.cat(g, 1)[0] for g in normal_g])                 # (N, 6, D)
    mittel = G.mean(0)
    N = len(fragen)
    for K in range(K_TRAIN):
        ergebnisse.append((f"K={K}", K, lauf(f"nur {K} Gedanken", K, lambda i, k, h: h)[0]))
    varianten = {
        "null": lambda i, k, h: torch.zeros_like(h),
        "rauschen": lambda i, k, h: (lambda r: r / r.norm() * h.norm())(torch.randn_like(h)),
        "mittel": lambda i, k, h: mittel[k].view(1, 1, -1),
        "vertauscht": lambda i, k, h: G[(i + 1) % N, k].view(1, 1, -1),
    }
    for name, f in varianten.items():
        ergebnisse.append((name, K_TRAIN, lauf(f"alle {name}", K_TRAIN, f)[0]))
    for kk in range(K_TRAIN):
        f = (lambda kk: lambda i, k, h: G[(i + 1) % N, k].view(1, 1, -1) if k == kk else h)(kk)
        ergebnisse.append((f"nur Gedanke {kk + 1} vertauscht", K_TRAIN, lauf(f"nur Gedanke {kk + 1} vertauscht", K_TRAIN, f)[0]))
    with open(a.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variante", "gedanken", "genauigkeit"])
        w.writerows(ergebnisse)
    print(f"-> {os.path.abspath(a.out)}")
    os._exit(0)   # Lehre aus run_mac.py: Prozess sicher beenden


if __name__ == "__main__":
    main()
