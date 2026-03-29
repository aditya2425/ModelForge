"""LLM-as-judge evaluation: use GPT-4 or Claude to score code reviews."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.llm.client import LLMClient


JUDGE_SYSTEM_PROMPT = """\
You are an expert code reviewer evaluating AI-generated code reviews.
You will be given: the original code, a reference (ideal) review, and a candidate review.
Score the candidate review on a scale of 1-10 based on:
1. Issue Identification (0-3): Did it correctly identify the main problem?
2. Explanation Quality (0-3): Is the explanation clear and accurate?
3. Actionability (0-2): Does it provide a concrete, correct fix?
4. Professionalism (0-2): Is the tone appropriate for a code review?

Respond ONLY with a JSON object:
{"score": <1-10>, "reasoning": "<brief explanation>", "issue_detected": <true/false>, "actionable": <true/false>}"""


@dataclass
class JudgeResult:
    """Result from LLM judge evaluation."""

    score: float
    reasoning: str
    issue_detected: bool
    actionable: bool


def build_judge_prompt(code: str, reference: str, candidate: str) -> str:
    """Build the user prompt for the LLM judge."""
    return (
        f"## Original Code\n```\n{code}\n```\n\n"
        f"## Reference Review\n{reference}\n\n"
        f"## Candidate Review\n{candidate}\n\n"
        f"Score the candidate review:"
    )


def parse_judge_response(response: str) -> JudgeResult:
    """Parse the JSON response from the LLM judge."""
    text = response.strip()

    # Strip markdown fences
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:])
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return JudgeResult(score=0.0, reasoning="Failed to parse judge response",
                          issue_detected=False, actionable=False)

    return JudgeResult(
        score=float(data.get("score", 0)),
        reasoning=str(data.get("reasoning", "")),
        issue_detected=bool(data.get("issue_detected", False)),
        actionable=bool(data.get("actionable", False)),
    )


def judge_review(
    llm: LLMClient,
    code: str,
    reference: str,
    candidate: str,
    delay: float = 1.0,
) -> JudgeResult:
    """Use an LLM to judge a code review."""
    prompt = build_judge_prompt(code, reference, candidate)

    response = llm.generate(
        system_prompt=JUDGE_SYSTEM_PROMPT,
        user_message=prompt,
        temperature=0.0,
        max_tokens=500,
    )

    if delay > 0:
        time.sleep(delay)

    return parse_judge_response(response)
