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


def vorwaerts(model, ids, modus, C, stoerung=None):
    """
    ids:      (B, L) Präfix, endet mit dem Start-Feld
    modus:    "coconut" | "pause" | "ohne"
    C:        Anzahl Gedanken bzw. Pause-Tokens
    stoerung: optional, Funktion (i, h) -> h, verändert Gedanke i vor dem Einspeisen (für Störungsexperimente)

    Rückgabe: logits (B, VOCAB) für das Antwort-Token, gedanken (B, C, D) oder None
    """
    B, dev = ids.shape[0], ids.device
    a_tok = torch.full((B, 1), TOK["[A]"], dtype=torch.long, device=dev)

    if modus == "ohne" or C == 0:
        out = model(input_ids=torch.cat([ids, a_tok], dim=1))
        return out.logits[:, -1], None

    if modus == "pause":
        p_tok = torch.full((B, C), TOK["<pause>"], dtype=torch.long, device=dev)
        out = model(input_ids=torch.cat([ids, p_tok, a_tok], dim=1))
        return out.logits[:, -1], None

    assert modus == "coconut", modus
    # 1. Pass: ganzes Präfix, KV-Cache merken
    out = model.transformer(input_ids=ids, use_cache=True)
    cache = out.past_key_values
    h = out.last_hidden_state[:, -1:, :]          # (B, 1, D) letzter Hidden State (nach ln_f) = Gedanke 1

    gedanken = []
    for i in range(C):
        if stoerung is not None:
            h = stoerung(i, h)
        gedanken.append(h)
        # Gedanke i als Eingabe-Embedding an Position L+i einspeisen
        out = model.transformer(inputs_embeds=h, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
        h = out.last_hidden_state[:, -1:, :]      # wird zum nächsten Gedanken

    # letzter Pass: Token [A]; seine Ausgabe sagt das Ziel vorher
    a_emb = model.transformer.wte(a_tok)
    out = model.transformer(inputs_embeds=a_emb, past_key_values=cache, use_cache=True)
    logits = model.lm_head(out.last_hidden_state[:, -1])
    return logits, torch.cat(gedanken, dim=1)
