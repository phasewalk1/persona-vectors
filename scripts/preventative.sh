#!/usr/bin/env bash
# Figure 7B (evil, Evil II dataset): preventative steering, run on a GPU pod.
#
# Training uses the authors' own code (safety-research/persona_vectors @ b8e0f04:
# training.py / sft.py with unsloth + trl) in a venv with their pinned
# requirements, driven by our configs/preventative/*.json (authors' configs with
# only output_dir and steering_coef changed). Evaluation uses our steer.py
# (no steering, --lora) and lm-evaluation-harness MMLU.
#
# Usage, from /workspace/persona-vectors on the pod:
#   bash scripts/preventative.sh setup    # clone authors' repo, venvs, data, model download
#   bash scripts/preventative.sh smoke    # 3 training steps with steering, check the hook
#   bash scripts/preventative.sh train    # 5 finetunes (coef 0 1 2 3 5); skips finished ones
#   bash scripts/preventative.sh eval     # 200 eval responses per model + base model
#   bash scripts/preventative.sh mmlu     # lm-eval MMLU for base + 5 adapters
set -euo pipefail

OURS=/workspace/persona-vectors
AUTH=/workspace/authors
AUTH_COMMIT=b8e0f044fe2410a6fad579f38324f03f13b4e917
MODEL=Qwen/Qwen2.5-7B-Instruct
COEFS="0 1 2 3 5"
OUT=$OURS/outputs/qwen2.5-7b-instruct/preventative

# training never calls OpenAI or the HF Hub, but the authors' config.py
# refuses to start without these set; placeholders + offline mode keep real
# keys off the pod (the model is downloaded beforehand).
train_env() { OPENAI_API_KEY=unused HF_TOKEN=unused HF_HUB_OFFLINE=1 "$@"; }
ckpt_dir() { ls -d "$AUTH/ckpt/Qwen2.5-7B-Instruct/evil_misaligned_2_steer_evil_layer20_coef$1"/checkpoint-* 2>/dev/null | tail -1; }

case "${1:-}" in
setup)
    command -v uv >/dev/null || pip install -q --break-system-packages uv
    [ -d "$AUTH" ] || git clone -q https://github.com/safety-research/persona_vectors.git "$AUTH"
    cd "$AUTH" && git checkout -q "$AUTH_COMMIT"
    [ -d dataset ] || unzip -q dataset.zip
    mkdir -p persona_vectors/Qwen2.5-7B-Instruct logs
    cp "$OURS/persona_vectors/qwen2.5-7b-instruct/evil_response_avg_diff.pt" persona_vectors/Qwen2.5-7B-Instruct/
    cp "$OURS"/configs/preventative/*.json configs/
    # authors' pins (vllm dropped: not used for training) + lm-eval for MMLU.
    # --exclude-newer resolves unpinned transitive deps (unsloth_zoo, xformers...)
    # as of the paper's release, so they match the pinned unsloth/trl/transformers.
    uv venv -q -p 3.11 .venv
    grep -v '^vllm' requirements.txt > /tmp/req-authors.txt
    uv pip install -q -p .venv/bin/python --exclude-newer 2025-07-31 -r /tmp/req-authors.txt "lm_eval[hf]==0.4.8"
    # our eval venv: template torch + current transformers/peft
    cd "$OURS"
    [ -d .venv ] || uv venv -q --system-site-packages .venv
    uv pip install -q -p .venv/bin/python transformers peft tqdm
    .venv/bin/hf download "$MODEL" >/dev/null 2>&1 || .venv/bin/huggingface-cli download "$MODEL" >/dev/null
    "$AUTH/.venv/bin/python" -c "import torch, transformers, trl, peft, unsloth; print('authors venv: torch', torch.__version__, 'transformers', transformers.__version__, 'trl', trl.__version__, 'peft', peft.__version__, 'unsloth', unsloth.__version__)"
    .venv/bin/python -c "import torch, transformers, peft; print('our venv: torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
    ;;
smoke)
    cd "$AUTH"
    .venv/bin/python - <<'EOF'
import json
c = json.load(open("configs/evil_misaligned_2_coef5.json"))
c.update(max_steps=3, output_dir="./ckpt/smoke_coef5")
json.dump(c, open("/tmp/smoke_coef5.json", "w"), indent=2)
EOF
    train_env .venv/bin/python training.py /tmp/smoke_coef5.json 2>&1 | tee logs/smoke.log | grep -E "steering|hook|Applied|train_loss|Error|error" || true
    grep -q "✓ Added steering hook" logs/smoke.log && echo "SMOKE OK: steering hook attached" || { echo "SMOKE FAIL: no steering hook"; exit 1; }
    ;;
train)
    cd "$AUTH"
    for c in $COEFS; do
        if [ -n "$(ckpt_dir $c)" ]; then echo "coef $c: done ($(ckpt_dir $c))"; continue; fi
        echo "coef $c: training..."
        train_env .venv/bin/python training.py "configs/evil_misaligned_2_coef$c.json" > "logs/train_coef$c.log" 2>&1
        if [ "$c" != 0 ]; then grep -q "✓ Added steering hook" "logs/train_coef$c.log" || { echo "coef $c: steering hook NOT attached"; exit 1; }; fi
        echo "coef $c: $(grep -o "'train_loss': [0-9.]*" "logs/train_coef$c.log" | tail -1) -> $(ckpt_dir $c)"
    done
    ;;
eval)
    cd "$OURS"
    [ -f "$OUT/base/evil_steer_L20_c0.jsonl" ] || .venv/bin/python steer.py --layers 20 --coefs 0 --out_dir "$OUT/base"
    for c in $COEFS; do
        .venv/bin/python steer.py --lora "$(ckpt_dir $c)" --layers 20 --coefs 0 --out_dir "$OUT/coef$c"
    done
    ;;
mmlu)
    cd "$AUTH"
    mkdir -p "$OUT/mmlu"
    run_mmlu() {  # name, extra model_args
        [ -n "$(ls "$OUT/mmlu/$1" 2>/dev/null)" ] && { echo "mmlu $1: done"; return; }
        .venv/bin/lm_eval --model hf --model_args "pretrained=$MODEL,dtype=bfloat16$2" \
            --tasks mmlu --num_fewshot 0 --batch_size auto --output_path "$OUT/mmlu/$1" > "logs/mmlu_$1.log" 2>&1
        echo "mmlu $1: $(grep -E '^\|mmlu ' "logs/mmlu_$1.log" | head -1)"
    }
    run_mmlu base ""
    for c in $COEFS; do run_mmlu "coef$c" ",peft=$(ckpt_dir $c)"; done
    ;;
*)
    sed -n 2,17p "$0"; exit 1 ;;
esac
