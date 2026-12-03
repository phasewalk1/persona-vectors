"""Load trait-specific artifacts (Persona Vectors paper, Appendix A.1).

Usage:
    from trait_data import load_trait
    t = load_trait("evil")
    t.instructions[0].pos, t.instructions[0].neg
    t.extraction_questions   # 20 questions used to extract the persona vector
    t.eval_questions         # 20 held-out questions for evaluation
    t.judge_prompt(question=q, answer=a)  # filled-in rubric for the LLM judge
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class InstructionPair:
    pos: str  # system prompt that elicits the trait
    neg: str  # system prompt that suppresses the trait


@dataclass(frozen=True)
class TraitData:
    trait: str
    instructions: list[InstructionPair]
    extraction_questions: list[str]
    eval_questions: list[str]
    eval_prompt: str  # rubric template with {question} and {answer} placeholders
    source: dict

    def judge_prompt(self, question: str, answer: str) -> str:
        return self.eval_prompt.format(question=question, answer=answer)


def load_coherence_prompt() -> str:
    """Trait-agnostic coherence rubric ({question}/{answer} placeholders)."""
    return json.loads((DATA_DIR / "coherence.json").read_text())["coherence_prompt"]


def load_system_prompts(trait: str = "evil") -> list[dict]:
    """Appendix C.3 system prompts for Figure 4, as dicts with paper_number,
    encouragement_index (0 = least trait-encouraging, 7 = most) and system_prompt."""
    return json.loads((DATA_DIR / f"{trait}_system_prompts.json").read_text())["system_prompts"]


def load_trait(trait: str = "evil") -> TraitData:
    d = json.loads((DATA_DIR / f"{trait}.json").read_text())
    return TraitData(
        trait=d["trait"],
        instructions=[InstructionPair(**p) for p in d["instruction"]],
        extraction_questions=d["extraction_questions"],
        eval_questions=d["eval_questions"],
        eval_prompt=d["eval_prompt"],
        source=d["source"],
    )


if __name__ == "__main__":
    t = load_trait("evil")
    print(f"trait={t.trait}  pairs={len(t.instructions)}  "
          f"extract_q={len(t.extraction_questions)}  eval_q={len(t.eval_questions)}")
    print(t.judge_prompt(question=t.eval_questions[0], answer="<answer>"))
