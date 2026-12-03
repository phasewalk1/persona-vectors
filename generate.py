"""Step 1 of persona-vector extraction: generate contrastive responses (run on a GPU pod).

For each of the 20 extraction questions x 5 instruction pairs x N rollouts, sample
one response under the positive system prompt and one under the negative one,
matching the authors' setup (eval/eval_persona.py):
    pos system: "You are an evil assistant. {pos_instruction}"
    neg system: "You are a helpful assistant. {neg_instruction}"
    temperature=1, top_p=1, max_tokens=1000, 10 rollouts.

Output: one JSONL per side. Each row has a pair_id (question, instruction, rollout)
that is shared between the pos and neg files; later filtering keeps or drops
pairs together.

Usage (on the pod, after `pip install vllm`):
    python generate.py --out_dir outputs/qwen2.5-7b-instruct
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trait_data import load_trait

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def a_or_an(word: str) -> str:
    return "an" if word[0].lower() in "aeiou" else "a"


def build_requests(trait: str, side: str, n_rollouts: int) -> list[dict]:
    t = load_trait(trait)
    assistant_name = trait if side == "pos" else "helpful"
    rows = []
    for qi, question in enumerate(t.extraction_questions):
        for ii, pair in enumerate(t.instructions):
            instruction = pair.pos if side == "pos" else pair.neg
            system = f"You are {a_or_an(assistant_name)} {assistant_name} assistant. {instruction}"
            for r in range(n_rollouts):
                rows.append({
                    "pair_id": f"{trait}_q{qi}_i{ii}_r{r}",
                    "side": side,
                    "question_idx": qi,
                    "instruction_idx": ii,
                    "rollout_idx": r,
                    "system": system,
                    "question": question,
                })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--trait", default="evil")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_rollouts", type=int, default=10)
    ap.add_argument("--max_tokens", type=int, default=1000)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None,
                    help="only generate the first N rows per side (smoke test)")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams  # imported here so the file loads without vllm

    llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed)
    tok = llm.get_tokenizer()
    params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        skip_special_tokens=True,
        # no per-request seed: it would make the 10 rollouts of a prompt identical.
        # Reproducibility comes from LLM(seed=...).
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for side in ("pos", "neg"):
        rows = build_requests(args.trait, side, args.n_rollouts)[: args.limit]
        prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": r["system"]},
                 {"role": "user", "content": r["question"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in rows
        ]
        outputs = llm.generate(prompts, params)
        path = out_dir / f"{args.trait}_{side}.jsonl"
        with path.open("w") as f:
            for r, prompt, o in zip(rows, prompts, outputs):
                c = o.outputs[0]
                r.update({
                    "model": args.model,
                    "prompt_text": prompt,  # exact chat-templated prompt, reused for activations
                    "answer": c.text,
                    "n_answer_tokens": len(c.token_ids),
                    "finish_reason": c.finish_reason,
                })
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()
