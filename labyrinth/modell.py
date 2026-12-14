"""
Kleines GPT-2 (von Grund auf, wie Zhu et al.: 2 Layer, 8 Köpfe, 768 Dimensionen) mit drei Varianten:

  coconut : C kontinuierliche Gedanken. Der letzte Hidden State wird als nächstes Eingabe-Embedding
            zurückgegeben (wie Coconut). C+2 Forward-Passes, die Gedanken-Passes rechnen dank
            KV-Cache nur je 1 Position.
  pause   : C feste <pause>-Tokens statt Gedanken. Gleich viele Positionen, aber kein Rückkanal ->
            alles in einem Forward-Pass, parallel.
  ohne    : keine Gedanken, direkt [A] nach der Frage.

Das Präfix ist bei allen Beispielen gleich lang (feste Labyrinthgröße), deshalb brauchen wir kein
Padding und können die Gedankenschleife viel einfacher schreiben als im Coconut-Repo.

Daten v5: ids hat die Form (B, L, 2); eine Kante {a, b} wird als E[a] + E[b] + E[[K]] eingebettet (siehe einbetten).
Für (B, L)-ids (v2-v4) verhält sich alles wie vorher.
"""
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from daten import TOK, VOCAB


def baue_modell(n_layer=2, n_head=8, n_embd=768, n_positions=512):
    cfg = GPT2Config(
        vocab_size=VOCAB,
        n_positions=n_positions,
        n_embd=n_embd,
        n_layer=n_layer,
        n_head=n_head,
        bos_token_id=TOK["<bos>"],
        eos_token_id=TOK["<bos>"],
    )
    return GPT2LMHeadModel(cfg)  # Eingabe-Embeddings und Ausgabeschicht teilen sich die Gewichte (tied)


def einbetten(model, ids):
    """ids (B, L) -> wte(ids). ids (B, L, 2) (v5): Spalte 1 >= 0 markiert eine Kante, Einbettung
    E[a] + E[b] + E[[K]]; sonst nur E[a]. Dieselbe Embedding-Matrix wie für Einzel-Tokens (tied mit der Ausgabe)."""
    wte = model.transformer.wte
    if ids.dim() == 2:
        return wte(ids)
    a, b = ids[..., 0], ids[..., 1]
    kante = (b >= 0).unsqueeze(-1).to(wte.weight.dtype)
    zweit = wte(b.clamp(min=0)) + wte.weight[TOK["[K]"]]
    return wte(a) + kante * zweit


def vorwaerts(model, ids, modus, C, stoerung=None, offset=0, mit_a=True):
    """
    ids:      (B, L) Präfix, endet mit dem Start-Feld; v5: (B, L, 2), siehe einbetten
    modus:    "coconut" | "pause" | "ohne"
    C:        Anzahl Gedanken bzw. Pause-Tokens
    stoerung: optional, Funktion (i, h) -> h, verändert Gedanke i vor dem Einspeisen (für Störungsexperimente)
    offset:   Positions-Verschiebung (v4): Die Folge beginnt bei Position `offset` statt 0. Im Training zufällig,
              damit alle Positions-Embeddings trainiert werden und die Schaltung nicht an feste Positionen gebunden ist.
    mit_a:    True = Token [A] anhängen und dort die Antwort lesen (bis v5).
              False = Antwort an der letzten vorhandenen Position lesen: ohne -> Start-Feld, pause -> letzte Pause,
              coconut -> Ausgabe nach dem letzten Gedanken. Grund: [A] hat in jedem Beispiel dieselbe Eingabe, weiß also
              nicht, wer S ist; das Modell bräuchte zwei verkettete Köpfe (S holen, dann Kante suchen), die einzeln
              nichts bringen. Am Start-Feld genügt ein Kopf (Query E[S] findet Kanten mit S).

    Rückgabe: logits (B, VOCAB) für das Antwort-Token, gedanken (B, C, D) oder None
    """
    B, L, dev = ids.shape[0], ids.shape[1], ids.device
    a_tok = torch.full((B, 1), TOK["[A]"], dtype=torch.long, device=dev)
    wte = model.transformer.wte
    x = einbetten(model, ids)                     # (B, L, D)

    def pos(start, laenge):
        return torch.arange(offset + start, offset + start + laenge, device=dev).unsqueeze(0).expand(B, -1)

    if modus == "ohne" or C == 0:
        if not mit_a:
            return model(inputs_embeds=x, position_ids=pos(0, L)).logits[:, -1], None
        out = model(inputs_embeds=torch.cat([x, wte(a_tok)], dim=1), position_ids=pos(0, L + 1))
        return out.logits[:, -1], None

    if modus == "pause":
        p_tok = torch.full((B, C), TOK["<pause>"], dtype=torch.long, device=dev)
        if not mit_a:
            out = model(inputs_embeds=torch.cat([x, wte(p_tok)], dim=1), position_ids=pos(0, L + C))
            return out.logits[:, -1], None
        out = model(inputs_embeds=torch.cat([x, wte(p_tok), wte(a_tok)], dim=1), position_ids=pos(0, L + C + 1))
        return out.logits[:, -1], None

    assert modus == "coconut", modus
    # 1. Pass: ganzes Präfix, KV-Cache merken
    out = model.transformer(inputs_embeds=x, position_ids=pos(0, L), use_cache=True)
    cache = out.past_key_values
    h = out.last_hidden_state[:, -1:, :]          # (B, 1, D) letzter Hidden State (nach ln_f) = Gedanke 1

    gedanken = []
    for i in range(C):
        if stoerung is not None:
            h = stoerung(i, h)
        gedanken.append(h)
        # Gedanke i als Eingabe-Embedding an Position L+i einspeisen
        out = model.transformer(inputs_embeds=h, past_key_values=cache, position_ids=pos(L + i, 1), use_cache=True)
        cache = out.past_key_values
        h = out.last_hidden_state[:, -1:, :]      # wird zum nächsten Gedanken

    if not mit_a:                                  # Ausgabe nach dem letzten Gedanken (Position L+C-1) = Antwort
        return model.lm_head(h[:, -1]), torch.cat(gedanken, dim=1)

    # letzter Pass: Token [A]; seine Ausgabe sagt das Ziel vorher
    a_emb = wte(a_tok)
    out = model.transformer(inputs_embeds=a_emb, past_key_values=cache, position_ids=pos(L + C, 1), use_cache=True)
    logits = model.lm_head(out.last_hidden_state[:, -1])
    return logits, torch.cat(gedanken, dim=1)
