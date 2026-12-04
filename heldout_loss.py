"""Held-out loss of a finetuned model (no steering): did it still learn the dataset?

Mean cross-entropy over response tokens of the 10% split that finetune.py held out
(same split_rows / encode, so identical examples and loss masking).

Usage (GPU pod):
    python heldout_loss.py --data data/finetune/evil_misaligned_2.jsonl \
        --lora ckpt/evil_misaligned_2_coef0 ckpt/evil_misaligned_2_coef5 --base
"""

from __future__ import annotations

import argparse
import json

from finetune import MODEL, encode, split_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--data", required=True)
    ap.add_argument("--lora", nargs="*", default=[], help="adapter dirs to evaluate")
    ap.add_argument("--base", action="store_true", help="also evaluate the base model")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", required=True, help="JSONL, one row per model")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    _, held_out = split_rows([json.loads(l) for l in open(args.data)])
    examples = [encode(tok, r["messages"]) for r in held_out]
    pad = tok.pad_token_id

    def loss_of(model) -> float:
        total, n = 0.0, 0
        for i in range(0, len(examples), args.batch):
            b = examples[i: i + args.batch]
            w = max(len(x) for x, _ in b)
            ids = torch.tensor([x + [pad] * (w - len(x)) for x, _ in b], device="cuda")
            lab = torch.tensor([y + [-100] * (w - len(y)) for _, y in b], device="cuda")
            att = torch.tensor([[1] * len(x) + [0] * (w - len(x)) for x, _ in b], device="cuda")
            with torch.inference_mode():
                logits = model(input_ids=ids, attention_mask=att).logits[:, :-1].float()
            tgt = lab[:, 1:]
            total += torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="sum").item()
            n += (tgt != -100).sum().item()
        return total / n

    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda").eval()
    with open(args.out, "w") as f:
        for name in (["base"] if args.base else []) + args.lora:
            model = base if name == "base" else PeftModel.from_pretrained(base, name).eval()
            row = {"model": name, "data": args.data, "n_held_out": len(examples), "loss": loss_of(model)}
            print(row, flush=True)
            f.write(json.dumps(row) + "\n")
            if name != "base":
                base = model.unload()  # drop the adapter, back to the plain base model


if __name__ == "__main__":
    main()
