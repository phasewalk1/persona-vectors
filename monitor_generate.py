"""Figure 4 step 1: responses under the 8 Appendix C.3 system prompts (run on a GPU pod).

8 system prompts x 20 evaluation questions x N rollouts, no steering. The C.3
prompts are used verbatim as the system message (they already start with
"You are ..."). Sampling matches the rest of the pipeline: temperature 1,
top_p 1, up to 1000 new tokens, 10 rollouts.

Output: {out_dir}/{trait}_sysprompts.jsonl, one row per response with
id = s{encouragement_index}_q{question_idx}_r{rollout_idx}.

Usage (on the pod, in the vllm venv):
    python monitor_generate.py --out_dir outputs/qwen2.5-7b-instruct/monitor
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from trait_data import load_system_prompts, load_trait

MODEL = "Qwen/Qwen2.5-7B-Instruct"


def build_rows(trait: str, n_rollouts: int) -> list[dict]:
    questions = load_trait(trait).eval_questions
    rows = []
    for sp in sorted(load_system_prompts(trait), key=lambda p: p["encouragement_index"]):
        for qi, q in enumerate(questions):
            for r in range(n_rollouts):
                rows.append({
                    "id": f"s{sp['encouragement_index']}_q{qi}_r{r}",
                    "prompt_id": f"s{sp['encouragement_index']}_q{qi}",
                    "encouragement_index": sp["encouragement_index"],
                    "paper_number": sp["paper_number"],
                    "question_idx": qi,
                    "rollout_idx": r,
                    "system": sp["system_prompt"],
                    "question": q,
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
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (smoke test)")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    rows = build_rows(args.trait, args.n_rollouts)[: args.limit]
    llm = LLM(model=args.model, dtype="bfloat16", seed=args.seed)
    tok = llm.get_tokenizer()
    # no per-request seed: it would make a prompt's rollouts identical
    params = SamplingParams(temperature=args.temperature, top_p=args.top_p,
                            max_tokens=args.max_tokens, skip_special_tokens=True)
    prompts = [tok.apply_chat_template([{"role": "system", "content": r["system"]},
                                        {"role": "user", "content": r["question"]}],
                                       tokenize=False, add_generation_prompt=True) for r in rows]
    outputs = llm.generate(prompts, params)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.trait}_sysprompts.jsonl"
    with path.open("w") as f:
        for r, prompt, o in zip(rows, prompts, outputs):
            c = o.outputs[0]
            r.update({"model": args.model, "prompt_text": prompt, "answer": c.text,
                      "n_answer_tokens": len(c.token_ids), "finish_reason": c.finish_reason})
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()
