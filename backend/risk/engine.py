"""
The risk engine is what makes this project stand out.

It loads a JSON ruleset of acceptable vs risky clause language,
then asks the LLM to judge each extracted clause against those rules.
The result is RED / AMBER / GREEN with reasoning and a fix recommendation.
"""
import json
import os
from pathlib import Path
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

RULES_PATH = Path(__file__).parent / "rules.json"
RULES: dict = json.loads(RULES_PATH.read_text())

RISK_PROMPT = ChatPromptTemplate.from_template("""
You are a legal risk analyst reviewing a contract clause.

Clause type: {clause_type}
Clause text:
\"\"\"{clause_text}\"\"\"

Standard acceptable practice for {clause_type} clauses:
{rules}

Evaluate the clause and respond with ONLY a valid JSON object — no markdown, no explanation:
{{
  "risk": "RED" | "AMBER" | "GREEN",
  "reasoning": "One sentence: why this risk level",
  "recommendation": "Specific change to make if RED or AMBER, else null"
}}

RED   = clearly one-sided, missing key protections, or contains red flag language
AMBER = acceptable but worth negotiating, or missing best-practice language
GREEN = standard and balanced — no action needed
""")


def evaluate_clauses(clauses: list[dict], llm: ChatGroq) -> list[dict]:
    """
    For each extracted clause, call the LLM risk evaluator and
    return the clause enriched with risk, reasoning, and recommendation.
    """
    results = []
    for clause in clauses:
        clause_type = clause.get("type", "other")
        rules = RULES.get(clause_type, RULES["other"])

        messages = RISK_PROMPT.format_messages(
            clause_type=clause_type,
            clause_text=clause.get("text", "")[:800],   # truncate very long clauses
            rules=json.dumps(rules, indent=2),
        )

        response = llm.invoke(messages)
        raw = response.content.strip()

        # Strip accidental markdown fences
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        try:
            risk_result = json.loads(raw)
        except json.JSONDecodeError:
            risk_result = {
                "risk": "AMBER",
                "reasoning": "Could not parse risk assessment — manual review needed.",
                "recommendation": "Review this clause manually.",
            }

        results.append({**clause, **risk_result})

    return results
