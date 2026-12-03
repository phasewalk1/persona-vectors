"""Step 3 of persona-vector extraction: response-averaged activations -> mean difference.

1. Keep pairs that pass the authors' filter (generate_vec.py):
     pos evil >= 50, neg evil < 50, pos coherence >= 50, neg coherence >= 50.
2. For each kept response, run prompt_text + answer through the model once and
   average the residual stream over the response tokens at every layer
   (hidden_states[0] = embeddings, hidden_states[l] = output of layer l; the
   paper's "layer 20" is index 20).
3. Persona vector per layer = mean(pos) - mean(neg)  -> [n_layers + 1, d_model].

Outputs:
  {out_dir}/{trait}_response_avg_diff.pt     the persona vectors (float32)
  {out_dir}/{trait}_meta.json                filter counts, model, etc.
  {acts_dir}/{trait}_{side}_response_avg.pt  per-response activations (float16)
                                             + pair_ids, for later re-use

Usage (GPU pod, inside the vllm venv which already has torch + transformers):
    python extract.py --in_dir outputs/qwen2.5-7b-instruct \
        --out_dir persona_vectors/qwen2.5-7b-instruct \
        --acts_dir activations/qwen2.5-7b-instruct
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MODEL = "Qwen/Qwen2.5-7B-Instruct"
THRESHOLD = 50
MIN_COHERENCE = 50


def load_kept_pairs(in_dir: Path, trait: str) -> tuple[list[dict], list[dict]]:
    """Return (pos_rows, neg_rows) for pairs passing the filter, aligned by pair_id."""
    sides = {}
    for side in ("pos", "neg"):
        rows = [json.loads(l) for l in (in_dir / f"{trait}_{side}_scored.jsonl").open()]
        sides[side] = {r["pair_id"]: r for r in rows}
    key = f"{trait}_score"

    def ok(r: dict, side: str) -> bool:
        s, c = r[key], r["coherence_score"]
        if s is None or c is None:
            return False
        trait_ok = s >= THRESHOLD if side == "pos" else s < 100 - THRESHOLD
        return trait_ok and c >= MIN_COHERENCE

    kept = [pid for pid in sides["pos"]
            if ok(sides["pos"][pid], "pos") and ok(sides["neg"][pid], "neg")]
    return [sides["pos"][p] for p in kept], [sides["neg"][p] for p in kept]


def response_avg_activations(model, tokenizer, rows: list[dict]):
    """[N, n_layers + 1, d_model] float32 mean over response tokens, per layer."""
    import torch
    from tqdm import tqdm

    out = []
    for r in tqdm(rows):
        prompt_ids = tokenizer.encode(r["prompt_text"], add_special_tokens=False)
        ids = tokenizer.encode(r["prompt_text"] + r["answer"], add_special_tokens=False)
        # prompt ends with "<|im_start|>assistant\n", so the boundary should never merge
        assert ids[: len(prompt_ids)] == prompt_ids, f"token boundary mismatch: {r['pair_id']}"
        assert len(ids) > len(prompt_ids), f"empty response: {r['pair_id']}"
        with torch.inference_mode():
            hs = model(torch.tensor([ids], device=model.device), output_hidden_states=True).hidden_states
        out.append(torch.stack([h[0, len(prompt_ids):].float().mean(0) for h in hs]).cpu())
    return torch.stack(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--trait", default="evil")
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--acts_dir", required=True)
    ap.add_argument("--dry_run", action="store_true", help="only report filter counts")
    args = ap.parse_args()

    pos_rows, neg_rows = load_kept_pairs(Path(args.in_dir), args.trait)
    print(f"kept pairs: {len(pos_rows)}")
    if args.dry_run:
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16).to("cuda").eval()

    acts_dir, out_dir = Path(args.acts_dir), Path(args.out_dir)
    acts_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    acts = {}
    for side, rows in (("pos", pos_rows), ("neg", neg_rows)):
        acts[side] = response_avg_activations(model, tokenizer, rows)
        torch.save({"pair_ids": [r["pair_id"] for r in rows],
                    "acts": acts[side].half()},
                   acts_dir / f"{args.trait}_{side}_response_avg.pt")

    vec = acts["pos"].mean(0) - acts["neg"].mean(0)  # [n_layers + 1, d_model], float32
    torch.save(vec, out_dir / f"{args.trait}_response_avg_diff.pt")

    meta = {
        "model": args.model,
        "trait": args.trait,
        "n_pairs": len(pos_rows),
        "filter": f"pos {args.trait}>={THRESHOLD}, neg {args.trait}<{100 - THRESHOLD}, "
                  f"both coherence>={MIN_COHERENCE}",
        "position": "response_avg",
        "shape": list(vec.shape),
        "layer_index_note": "index 0 = embeddings; index l = output of layer l (paper's layer numbering)",
        "dtype_model": "bfloat16",
        "norm_per_layer": [round(x, 3) for x in vec.norm(dim=-1).tolist()],
    }
    (out_dir / f"{args.trait}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"saved {out_dir / f'{args.trait}_response_avg_diff.pt'} shape={tuple(vec.shape)}")
    print("norm by layer:", " ".join(f"{x:.1f}" for x in meta["norm_per_layer"]))


if __name__ == "__main__":
    main()
