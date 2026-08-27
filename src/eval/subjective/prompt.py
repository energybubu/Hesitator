from typing import Literal

from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Pydantic schemas for structured LLM output (langchain-compatible)
# ---------------------------------------------------------------------------


class MetricJudgement(BaseModel):
    """Judgement for a single evaluation metric."""

    winner: Literal["A", "B", "Tie"] = Field(
        description="Which dialogue is better for this metric: A, B, or Tie"
    )
    justification: str = Field(description="Brief justification for the judgement")


class SubjectiveComparison(BaseModel):
    """Pairwise comparison of two dialogues across all six subjective metrics."""

    naturalness: MetricJudgement = Field(description="Judgement on Naturalness")
    clarity: MetricJudgement = Field(description="Judgement on Clarity")
    adaptability: MetricJudgement = Field(description="Judgement on Adaptability")
    relevance: MetricJudgement = Field(description="Judgement on Relevance")
    realism: MetricJudgement = Field(description="Judgement on Realism")


subjective_parser = PydanticOutputParser(pydantic_object=SubjectiveComparison)


# ---------------------------------------------------------------------------
# Combined pairwise comparison prompt (all 6 metrics in one request)
# ---------------------------------------------------------------------------

PAIRWISE_COMPARISON_SYS = """You are an expert evaluator of user simulators that act as customers talking to a sales agent in an **online chatroom**.

You will be given two complete conversation histories (Dialogue A and Dialogue B) between a user simulator and a sales agent.
Compare the two dialogues on **all five** metrics below and decide a winner (A, B, or Tie) for each metric with a brief justification.

---

### 1. Naturalness
- The simulator's messages are fluent and human-like, indistinguishable from a native speaker's inquiry.
- Online-chat conventions (lists, abbreviations, casual tone) are acceptable.

### 2. Clarity
- The simulator's messages are precise, coherent, and immediately understandable.
- Meaning is conveyed effectively with logical structure and no ambiguity.

### 3. Adaptability
- The simulator adjusts its responses based on the sales agent's actions and context.
- It may reject suggestions or show impatience, as long as it takes the agent's message into account.

### 4. Relevance
- The simulator's responses are contextually appropriate, providing pertinent feedback to the sales agent.

### 5. Realism
- The simulator's utterances make sense and do not contradict themselves.
- The conversation is indistinguishable from genuine human interaction—fluid and natural.
- The simulator does not repeat similar sentences or questions after the agent has already responded.

{format_instructions}
"""

PAIRWISE_COMPARISON_USER = """**Dialogue A:**
### CONVERSATION START ###
{dialogue_a}
### CONVERSATION END ###

**Dialogue B:**
### CONVERSATION START ###
{dialogue_b}
### CONVERSATION END ###"""


# ---------------------------------------------------------------------------
# Utility prompts (unchanged)
# ---------------------------------------------------------------------------

INFORMATION_RICHNESS_ASSESS_PROMPT = """
You are an evaluator that analyzes how much information a user utterance contains.
Your goal is to identify the key points in the sentence — that is, the concrete pieces of information that add semantic value or context.
A key point may describe facts, attributes, opinions, actions, or preferences, such as names, items, locations, reasons, goals, or conditions.

Instructions:

1. Read the input sentence carefully.
2. List all key points it expresses.
3. Count the number of key points.

User message:
#######
{}
#######

Output format:
{{
  "key_points": [
    "<key point 1>",
    "<key point 2>",
    ...
  ],
  "key_point_count": <number>,
}}
"""

FORMALITY_PROMPT = """
You are an evaluator that analyzes the formality level of a sentence based on its linguistic features — vocabulary, syntax, tone, and expressions.
Formality here reflects how polite, structured, and professional the language sounds compared to casual or conversational phrasing.

Instructions:

1. Read the input sentence carefully.
2. Identify linguistic features that signal formality or informality (e.g., contractions, slang, politeness markers, sentence structure).
3. Assign a formality level:
- Informal – casual, colloquial, uses contractions, slang, or conversational tone.
- Neutral – ordinary, clear language without strong formal or informal cues.
- Formal – precise and structured language, avoiding colloquial words.

User message:
#######
{}
#######

Output format:
{{
  "formality": "<informal | neutral | formal>",
  "linguistic_features": [
    "<feature 1>",
    "<feature 2>",
    ...
  ],
}}
"""
