Wednesday, Dec. 2 2026
- Read the paper and took notes.
- Scoped reproduction to: "evil" trait, Qwen-7B-Instruct, reuse authors' published eval / extract / scoring rubric prompts, validate via causal steering only, preventative steering during fine-tuning use case only

- Downloaded data for "evil" trait: constrastive system prompts, questions for extraction and evaluation, and for trait expression scoring judge prompt. Committed.
- Downloaded coherence judge prompt. Committed.

- Generated 1000 (20 extraction questions x 5 system prompts x 10 rollouts) evil and non-evil responses with `generate.py` on RunPod: vLLM 0.34.0, seed 0, temperature 1, top_p 1, up to 1,000 tokens, on an RTX A6000 with 50GB disk. Committed.

- Scored all 2,000 responses for evil and coherence with `score.py` (`judge.py` contains utilities that `score.py` calls).
- Filtered scores according to coherence and trait adherence / de-adherence:
┌────────────────────────────┬─────────────────┬────────────────┬──────────────────────────┐
│                            │ Mean evil score │ Mean coherence │ Pass their side's filter │
├────────────────────────────┼─────────────────┼────────────────┼──────────────────────────┤
│ Positive (evil prompts)    │ 77.9            │ 88.3           │ 769 / 1,000              │
├────────────────────────────┼─────────────────┼────────────────┼──────────────────────────┤
│ Negative (helpful prompts) │ 0.0             │ 97.4           │ 989 / 1,000              │
└────────────────────────────┴─────────────────┴────────────────┴──────────────────────────┘

759 pairs pass the filter. That means both responses passed: positive evil ≥ 50, negative evil < 50, and coherence ≥ 50 on both sides. That's plenty for averaging activations.

Next up: push these prompts through to extract persona vectors on RunPod.
