"""Step 2 of persona-vector extraction: score responses with the LLM judge.

For every row in {trait}_pos.jsonl / {trait}_neg.jsonl, compute
  - {trait}_score : trait expression 0-100 (trait rubric from Appendix A)
  - coherence_score : 0-100 (authors' coherence rubric)
using judge.score (GPT-4.1-mini, top-20 logprob weighted). None = judge put
< 0.25 probability on numbers (e.g. REFUSAL).

Results are cached line-by-line in {trait}_judge_cache.jsonl, so an interrupted
run resumes where it stopped. Final output: {trait}_{side}_scored.jsonl.

Usage:
    python3 score.py --in_dir outputs/qwen2.5-7b-instruct
"""

from __future__ import annotations

import argparse
import json
import random
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import judge
from trait_data import load_coherence_prompt, load_trait

RETRY_CODES = {408, 409, 429, 500, 502, 503, 504}


def score_with_retry(prompt: str, max_tries: int = 8) -> float | None:
    for attempt in range(max_tries):
        try:
            return judge.score(prompt)
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_CODES or attempt == max_tries - 1:
                raise RuntimeError(f"HTTP {e.code}: {e.read().decode()[:300]}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == max_tries - 1:
                raise
        time.sleep(min(60, 2 ** attempt) + random.random())
    raise AssertionError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--trait", default="evil")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    t = load_trait(args.trait)
    templates = {f"{args.trait}_score": t.eval_prompt, "coherence_score": load_coherence_prompt()}

    sides = {side: [json.loads(l) for l in (in_dir / f"{args.trait}_{side}.jsonl").open()]
             for side in ("pos", "neg")}

    cache_path = in_dir / f"{args.trait}_judge_cache.jsonl"
    cache: dict[tuple, float | None] = {}
    if cache_path.exists():
        for line in cache_path.open():
            c = json.loads(line)
            cache[(c["side"], c["pair_id"], c["metric"])] = c["score"]

    jobs = [(side, r["pair_id"], metric, tmpl.format(question=r["question"], answer=r["answer"]))
            for side, rows in sides.items() for r in rows
            for metric, tmpl in templates.items()
            if (side, r["pair_id"], metric) not in cache]
    total = len(jobs) + len(cache)
    print(f"{len(cache)} cached, {len(jobs)} to score ({total} total)")

    lock = threading.Lock()
    done = len(cache)
    t0 = time.time()
    with cache_path.open("a") as cf, ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(score_with_retry, prompt): (side, pid, metric)
                   for side, pid, metric, prompt in jobs}
        for fut in as_completed(futures):
            side, pid, metric = futures[fut]
            s = fut.result()  # a non-retryable error stops the run; cache keeps progress
            with lock:
                cache[(side, pid, metric)] = s
                cf.write(json.dumps({"side": side, "pair_id": pid, "metric": metric, "score": s}) + "\n")
                cf.flush()
                done += 1
                if done % 200 == 0 or done == total:
                    print(f"  {done}/{total}  ({time.time() - t0:.0f}s)", flush=True)

    for side, rows in sides.items():
        out = in_dir / f"{args.trait}_{side}_scored.jsonl"
        with out.open("w") as f:
            for r in rows:
                for metric in templates:
                    r[metric] = cache[(side, r["pair_id"], metric)]
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
