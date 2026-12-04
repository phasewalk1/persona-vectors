"""Score responses with the LLM judge (trait expression + coherence).

For every row of each input JSONL (fields: question, answer, and a unique id),
compute
  - {trait}_score : trait expression 0-100 (trait rubric from Appendix A)
  - coherence_score : 0-100 (authors' coherence rubric)
using judge.score (GPT-4.1-mini, top-20 logprob weighted). None = judge put
< 0.25 probability on numbers (e.g. REFUSAL).

For X.jsonl, results are cached line by line in X_judge_cache.jsonl (so an
interrupted run resumes) and written to X_scored.jsonl. All files are scored
through one shared worker pool.

Usage:
    # extraction responses (rows keyed by pair_id)
    python3 score.py outputs/qwen2.5-7b-instruct/evil_pos.jsonl \
        outputs/qwen2.5-7b-instruct/evil_neg.jsonl --id_field pair_id
    # steering grid (rows keyed by id)
    python3 score.py outputs/qwen2.5-7b-instruct/steering/evil_steer_L*_c*[0-9].jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import socket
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
        except (urllib.error.URLError, TimeoutError, ConnectionError, socket.timeout):  # socket.timeout: not a TimeoutError before 3.10
            if attempt == max_tries - 1:
                raise
        time.sleep(min(60, 2 ** attempt) + random.random())
    raise AssertionError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="input JSONL files (not *_scored / *_judge_cache)")
    ap.add_argument("--trait", default="evil")
    ap.add_argument("--rubric", default=None,
                    help='JSON with "metric" and "prompt" ({question}/{answer}); scored instead of the trait')
    ap.add_argument("--id_field", default="id")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    paths = [Path(f) for f in args.files]
    bad = [p for p in paths if p.stem.endswith(("_scored", "_judge_cache"))]
    if bad:
        raise SystemExit(f"refusing derived files as input: {[str(p) for p in bad]}")

    if args.rubric:
        r = json.loads(Path(args.rubric).read_text())
        templates = {r["metric"]: r["prompt"], "coherence_score": load_coherence_prompt()}
    else:
        templates = {f"{args.trait}_score": load_trait(args.trait).eval_prompt, "coherence_score": load_coherence_prompt()}

    rows: dict[Path, list[dict]] = {}
    caches: dict[Path, dict[tuple, float | None]] = {}
    jobs = []
    for p in paths:
        rows[p] = [json.loads(l) for l in p.open()]
        ids = [r[args.id_field] for r in rows[p]]
        assert len(set(ids)) == len(ids), f"duplicate {args.id_field} in {p}"
        cache_path = p.with_name(p.stem + "_judge_cache.jsonl")
        cache = {}
        if cache_path.exists():
            for line in cache_path.open():
                c = json.loads(line)
                cache[(c["id"], c["metric"])] = c["score"]
        caches[p] = cache
        for r in rows[p]:
            for metric, tmpl in templates.items():
                if (r[args.id_field], metric) not in cache:
                    jobs.append((p, r[args.id_field], metric,
                                 tmpl.format(question=r["question"], answer=r["answer"])))

    n_cached = sum(len(c) for c in caches.values())
    total = n_cached + len(jobs)
    print(f"{len(paths)} files: {n_cached} cached, {len(jobs)} to score ({total} total)")

    lock = threading.Lock()
    handles = {p: p.with_name(p.stem + "_judge_cache.jsonl").open("a") for p in paths}
    done, t0 = n_cached, time.time()
    try:
        with ThreadPoolExecutor(args.workers) as pool:
            futures = {pool.submit(score_with_retry, prompt): (p, rid, metric)
                       for p, rid, metric, prompt in jobs}
            for fut in as_completed(futures):
                p, rid, metric = futures[fut]
                s = fut.result()  # a non-retryable error stops the run; caches keep progress
                with lock:
                    caches[p][(rid, metric)] = s
                    handles[p].write(json.dumps({"id": rid, "metric": metric, "score": s}) + "\n")
                    handles[p].flush()
                    done += 1
                    if done % 500 == 0 or done == total:
                        print(f"  {done}/{total}  ({time.time() - t0:.0f}s)", flush=True)
    finally:
        for h in handles.values():
            h.close()

    for p in paths:
        out = p.with_name(p.stem + "_scored.jsonl")
        with out.open("w") as f:
            for r in rows[p]:
                for metric in templates:
                    r[metric] = caches[p][(r[args.id_field], metric)]
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(paths)} *_scored.jsonl files")


if __name__ == "__main__":
    main()
