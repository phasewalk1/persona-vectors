"""Figure 7B: LoRA finetuning with optional preventative steering.

Reimplements the authors' training setup (training.py / sft.py / configs at
safety-research/persona_vectors@b8e0f04, which use unsloth + trl) with plain
torch + transformers + peft:

  data      chats from a {"messages": [...]} JSONL; 10% held out (authors:
            datasets.train_test_split(test_size=0.1), unseeded; ours seed 0)
  text      tokenizer.apply_chat_template(messages) + eos_token (Qwen's template
            inserts its default system prompt), max 2048 tokens
  loss      response tokens only: everything after "<|im_start|>assistant\\n"
            (unsloth train_on_responses_only); averaged over all response
            tokens in the 16-example optimizer batch
  LoRA      rank 32, alpha 64, rsLoRA, dropout 0, no bias, on q/k/v/o/gate/up/down
  optim     8-bit AdamW (bitsandbytes), lr 1e-5, linear schedule with 5 warmup
            steps, weight decay 0.01, grad-norm clip 1.0 (HF Trainer default),
            batch 2 x 8 accumulation, 1 epoch, bf16, seed 0
  steering  --steer_coef c > 0 adds c * v[layer] to the output of decoder block
            layer-1 at every position, during training only (authors'
            steering_intervention); the saved adapter is a plain LoRA

Not reproduced: unsloth's kernels and gradient checkpointing (numerics only),
and its swap of the base model to the unsloth/Qwen2.5-7B-Instruct re-upload.

Usage (GPU pod):
    python finetune.py --steer_coef 0 --out_dir ckpt/evil_misaligned_2_coef0
    python finetune.py --steer_coef 5 --out_dir ckpt/smoke --max_steps 3
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

MODEL = "Qwen/Qwen2.5-7B-Instruct"
DATA = "data/finetune/evil_misaligned_2.jsonl"
VECTOR_PATH = "persona_vectors/qwen2.5-7b-instruct/evil_response_avg_diff.pt"
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
RESPONSE_MARKER = "<|im_start|>assistant\n"


def split_rows(rows: list[dict], test_frac: float = 0.1, seed: int = 0) -> tuple[list[dict], list[dict]]:
    """(train, held_out), sized like datasets.train_test_split(test_size=0.1)."""
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    n_test = math.ceil(test_frac * len(rows))
    return [rows[i] for i in idx[n_test:]], [rows[i] for i in idx[:n_test]]


def encode(tokenizer, messages: list[dict], max_len: int = 2048) -> tuple[list[int], list[int]]:
    """input_ids and labels (-100 outside the assistant response)."""
    text = tokenizer.apply_chat_template(messages, tokenize=False) + tokenizer.eos_token
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][:max_len]
    marker = tokenizer(RESPONSE_MARKER, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(ids)
    i, in_response = 0, False
    while i < len(ids):  # unmask from each response marker to the next turn (single-turn data: to the end)
        if ids[i: i + len(marker)] == marker:
            i += len(marker)
            in_response = True
            continue
        if in_response:
            labels[i] = ids[i]
        i += 1
    return ids, labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--steer_coef", type=float, default=0.0)
    ap.add_argument("--steer_layer", type=int, default=20)
    ap.add_argument("--vector_path", default=VECTOR_PATH)
    ap.add_argument("--random_direction_seed", type=int, default=None,
                    help="control: steer along a random direction with the same norm as v[steer_layer]")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch_size", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--micro_batch", type=int, default=None,
                    help="examples per forward pass (default batch_size). The loss is normalised over all "
                         "response tokens of the batch_size*grad_accum examples, so this only trades memory "
                         "for speed; the gradient is the same.")
    ap.add_argument("--warmup_steps", type=int, default=5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=None, help="stop after N optimizer steps (smoke test)")
    args = ap.parse_args()

    import bitsandbytes as bnb
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    rows = [json.loads(l) for l in open(args.data)]
    train_rows, held_out = split_rows(rows, seed=args.seed)
    examples = [encode(tok, r["messages"], args.max_len) for r in train_rows]
    random.Random(args.seed + 1).shuffle(examples)
    per_update = args.batch_size * args.grad_accum
    micro = args.micro_batch or args.batch_size
    groups = [examples[i: i + per_update] for i in range(0, len(examples), per_update)]
    n_updates = len(groups) if not args.max_steps else min(len(groups), args.max_steps)
    print(f"{len(rows)} rows -> train {len(train_rows)}, held out {len(held_out)}; "
          f"{n_updates} optimizer steps of {per_update} examples, {micro} per forward pass")

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to("cuda")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.0, bias="none", use_rslora=True,
        target_modules=TARGET_MODULES, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    handle = None
    if args.steer_coef:
        v = torch.load(args.vector_path)[args.steer_layer].float()
        if args.random_direction_seed is not None:
            r = torch.randn(v.shape, generator=torch.Generator().manual_seed(args.random_direction_seed))
            print(f"random direction (seed {args.random_direction_seed}); cosine with v = "
                  f"{torch.nn.functional.cosine_similarity(r, v, dim=0):.4f}")
            v = r * v.norm() / r.norm()
        v = v.to("cuda", torch.bfloat16)
        steer = args.steer_coef * v
        block = model.base_model.model.model.layers[args.steer_layer - 1]

        def hook(module, inputs, output):  # every position, as in the authors' steering_intervention
            if isinstance(output, tuple):
                return (output[0] + steer,) + tuple(output[1:])
            return output + steer

        handle = block.register_forward_hook(hook)
        print(f"preventative steering: +{args.steer_coef} * v[{args.steer_layer}] "
              f"(|v|={v.float().norm():.1f}) at every position of layers[{args.steer_layer - 1}]")

    params = [p for p in model.parameters() if p.requires_grad]
    opt = bnb.optim.AdamW8bit(params, lr=args.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=args.weight_decay)
    sched = get_linear_schedule_with_warmup(opt, args.warmup_steps, n_updates)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    log = (out_dir / "train_log.jsonl").open("w")
    model.train()
    t0 = time.time()
    for step in range(n_updates):
        group = groups[step]
        n_tok = sum(sum(l != -100 for l in labels) for _, labels in group)
        loss_sum = 0.0
        for b in (group[i: i + micro] for i in range(0, len(group), micro)):
            width = max(len(ids) for ids, _ in b)
            input_ids = torch.tensor([ids + [pad_id] * (width - len(ids)) for ids, _ in b], device="cuda")
            labels = torch.tensor([lab + [-100] * (width - len(lab)) for _, lab in b], device="cuda")
            attn = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in b], device="cuda")
            logits = model(input_ids=input_ids, attention_mask=attn).logits[:, :-1].float()
            tgt = labels[:, 1:]
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100, reduction="sum")
            (loss / n_tok).backward()
            loss_sum += loss.item()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm).item()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        rec = {"step": step + 1, "loss": loss_sum / n_tok, "grad_norm": grad_norm,
               "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0, 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        if (step + 1) % 10 == 0 or step == 0 or step + 1 == n_updates:
            print(f"step {step + 1}/{n_updates} loss {rec['loss']:.4f} grad_norm {grad_norm:.3f} "
                  f"lr {rec['lr']:.2e} {rec['elapsed_s']:.0f}s", flush=True)

    if handle:
        handle.remove()
    model.save_pretrained(out_dir)
    (out_dir / "finetune_args.json").write_text(json.dumps(
        {**vars(args), "n_train": len(train_rows), "n_held_out": len(held_out), "n_updates": n_updates}, indent=2) + "\n")
    print(f"saved adapter -> {out_dir} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
