"""
Perturbation test on the real Coconut checkpoint (ProsQA, GPT-2, 6 continuous thoughts; Dilgren & Wiegreffe 2026).
Counterpart of labyrinth/stoerung_raster.py: are the thoughts used? How many does the model need?

Own, slim generation (batch 1, greedy, KV cache), semantically like coconut/coconut.py:
  question + <|start-latent|>  ->  thought k = last hidden state (after ln_f) becomes the next input (K times)
  ->  <|end-latent|>  ->  answer greedy until <eos>.  Correct if the text after "#" == answer (as in run_mac.py).
Variants:
  normal              unchanged (control: must give 98.0 % = 490/500 from the reproduction)
  K=0..5              fewer thoughts than trained
  null / rauschen / mittel / vertauscht   all thoughts replaced (rauschen = noise with the same norm; mittel = mean
                      over all questions at the same position; vertauscht = thoughts of another question, same position)
  nur k vertauscht    only thought k replaced, the others are computed normally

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
def answer(model, emb, question_ids, start_id, end_id, eos_id, K, perturb, max_new=64):
    """Returns (answer token list, list of the K thoughts after perturbation)"""
    device = emb.weight.device

    # Question + <|start-latent|>
    out = model(input_ids=torch.tensor([question_ids + [start_id]], device=device),
                use_cache=True, output_hidden_states=True)
    past, h = out.past_key_values, out.hidden_states[-1][:, -1:]

    # K continuous thoughts
    thoughts = []
    for k in range(K):
        h = perturb(k, h)
        thoughts.append(h)
        out = model(inputs_embeds=h, past_key_values=past, use_cache=True, output_hidden_states=True)
        past, h = out.past_key_values, out.hidden_states[-1][:, -1:]

    # <|end-latent|>, then greedy decoding
    out = model(inputs_embeds=emb(torch.tensor([[end_id]], device=h.device)), past_key_values=past, use_cache=True)
    tokens = []
    for _ in range(max_new):
        token = int(out.logits[0, -1].argmax())
        if token == eos_id:
            break
        tokens.append(token)
        out = model(input_ids=torch.tensor([[token]], device=h.device), past_key_values=out.past_key_values,
                    use_cache=True)
    return tokens, thoughts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/prosqa-coconut/checkpoint_40")
    parser.add_argument("--daten", dest="data", default="data/prosqa_test.json")
    parser.add_argument("--anzahl", dest="count", type=int, default=500)
    parser.add_argument("--out", default="../latent-reasoning/repro_coconut/stoerung_prosqa.csv")
    args = parser.parse_args()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(0)

    # Tokenizer with the three Coconut tokens, model with the checkpoint weights
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    for token in ["<|start-latent|>", "<|end-latent|>", "<|latent|>"]:
        tokenizer.add_tokens(token)
    start_id = tokenizer.convert_tokens_to_ids("<|start-latent|>")
    end_id = tokenizer.convert_tokens_to_ids("<|end-latent|>")

    model = AutoModelForCausalLM.from_pretrained("openai-community/gpt2")
    model.resize_token_embeddings(len(tokenizer))
    state_dict = torch.load(args.ckpt, map_location="cpu")
    state_dict = {k.removeprefix("base_causallm."): v for k, v in state_dict.items() if k.startswith("base_causallm.")}
    print(model.load_state_dict(state_dict, strict=False))
    model.to(device).eval()
    emb = model.get_input_embeddings()

    data = json.load(open(args.data))[: args.count]
    questions = [tokenizer.encode(d["question"] + "\n", add_special_tokens=True) for d in data]
    correct_answers = [d["answer"] for d in data]

    def run(name, K, perturb):
        n_correct, all_thoughts = 0, []
        for i, question in enumerate(questions):
            tokens, thoughts = answer(model, emb, question, start_id, end_id, tokenizer.eos_token_id, K,
                                      lambda k, h: perturb(i, k, h))
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            n_correct += text.split("#")[-1].replace(",", "").strip() == correct_answers[i]
            all_thoughts.append(thoughts)
        print(f"{name:22s} {n_correct}/{len(questions)} = {n_correct / len(questions):.3f}", flush=True)
        return n_correct / len(questions), all_thoughts

    results = []
    accuracy, normal_thoughts = run("normal (6 Gedanken)", K_TRAIN, lambda i, k, h: h)
    results.append(("normal", K_TRAIN, accuracy))

    G = torch.stack([torch.cat(g, 1)[0] for g in normal_thoughts])                 # (N, 6, D)
    mean_thoughts = G.mean(0)
    N = len(questions)

    for K in range(K_TRAIN):
        results.append((f"K={K}", K, run(f"nur {K} Gedanken", K, lambda i, k, h: h)[0]))

    variants = {
        "null": lambda i, k, h: torch.zeros_like(h),
        "rauschen": lambda i, k, h: (lambda r: r / r.norm() * h.norm())(torch.randn_like(h)),
        "mittel": lambda i, k, h: mean_thoughts[k].view(1, 1, -1),
        "vertauscht": lambda i, k, h: G[(i + 1) % N, k].view(1, 1, -1),
    }
    for name, perturb in variants.items():
        results.append((name, K_TRAIN, run(f"alle {name}", K_TRAIN, perturb)[0]))

    for swapped_k in range(K_TRAIN):
        def swap_one(i, k, h, swapped_k=swapped_k):
            return G[(i + 1) % N, k].view(1, 1, -1) if k == swapped_k else h
        name = f"nur Gedanke {swapped_k + 1} vertauscht"
        results.append((name, K_TRAIN, run(name, K_TRAIN, swap_one)[0]))

    with open(args.out, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variante", "gedanken", "genauigkeit"])
        writer.writerows(results)
    print(f"-> {os.path.abspath(args.out)}")
    os._exit(0)   # lesson from run_mac.py: make sure the process ends


if __name__ == "__main__":
    main()
