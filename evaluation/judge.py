"""LLM judges of topic membership (OpenRouter): chat models and decision models.

``judge`` sends one request per (topic, document); ``judge_decision_batched`` puts several
candidates of one topic in a single request to a decision model (``liquid/d*``).
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd



PROMPT = """You evaluate a topic model. A TOPIC is described by its keywords and three of its most representative documents. Decide whether the CANDIDATE document genuinely belongs to this topic.

TOPIC keywords: {kw}
Representative documents:
{reps}

CANDIDATE document:
\"\"\"{doc}\"\"\"

Answer with JSON only: {{"belongs": "yes" or "no", "score": number between 0 and 1}}
score: 0 = unrelated or empty/noise, 0.5 = loosely related, 1 = clearly about this topic."""


def _clean(text: str, n: int) -> str:
    return re.sub(r"\s+", " ", text).strip()[:n]


PROMPT_DOCS = """You evaluate a topic model. A TOPIC is described by {n} of its most representative documents{with_kw}. Decide whether the CANDIDATE document is in the same topic as them.

{kw}Representative documents:
{reps}

CANDIDATE document:
\"\"\"{doc}\"\"\"

Answer with JSON only: {{"belongs": "yes" or "no", "score": number between 0 and 1}}
score: 0 = unrelated or empty/noise, 0.5 = loosely related, 1 = clearly the same topic."""

DECISION_QUESTION_DOCS = {"belongs": {
    "type": "choice",
    "instructions": "A TOPIC of a topic model is described by some of its most representative "
                    "documents (and possibly keywords). Decide whether the CANDIDATE document is "
                    "in the same topic as the representative documents.",
    "criteria": {"yes": "the candidate document is about the same topic as the representative documents",
                 "no": "the candidate document is about another subject, only loosely related, or empty/noise"}}}

DECISION_QUESTION = {"belongs": {
    "type": "choice",
    "instructions": "A TOPIC of a topic model is described by its keywords and three of its most "
                    "representative documents. Decide whether the CANDIDATE document genuinely "
                    "belongs to this topic.",
    "criteria": {"yes": "the candidate document is clearly about this topic",
                 "no": "the candidate document is unrelated, only loosely related, or empty/noise"}}}


def judge(prompts: list[str], model: str, api_key: str, workers: int = 16) -> pd.DataFrame:
    import requests

    if model.startswith("liquid/d"):      # decision models: OpenRouter /alpha/decisions
        def ask_decision(msg):
            state = msg.split("\n\n", 1)[1].rsplit("\n\nAnswer with JSON", 1)[0]
            err = ""
            for attempt in range(4):
                try:
                    r = requests.post("https://openrouter.ai/api/alpha/decisions", timeout=90,
                                      headers={"Authorization": f"Bearer {api_key}"},
                                      json={"model": model, "state": state,
                                            "questions": DECISION_QUESTION_DOCS
                                            if "is in the same topic as them" in msg
                                            else DECISION_QUESTION})
                    j = r.json(); a = j["answers"]["belongs"]
                    return {"belongs": a["choice"] == "yes",
                            "score": float(a["probabilities"]["yes"]),
                            "cost": j.get("usage", {}).get("cost", np.nan)}
                except Exception as e:
                    err = str(e)[:120]
                    time.sleep(2 * (attempt + 1))
            return {"belongs": np.nan, "score": np.nan, "cost": np.nan, "error": err}

        with ThreadPoolExecutor(workers) as ex:
            return pd.DataFrame(list(ex.map(ask_decision, prompts)))

    def ask(msg):
        err = ""
        for attempt in range(4):
            try:
                r = requests.post(
                    "https://openrouter.ai/api/v1/chat/completions", timeout=90,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"model": model, "messages": [{"role": "user", "content": msg}],
                          "temperature": 0, "max_tokens": 100,
                          "reasoning": {"enabled": False}, "usage": {"include": True}})
                j = r.json()
                o = json.loads(re.search(r"\{.*\}", j["choices"][0]["message"]["content"],
                                         re.S).group(0))
                return {"belongs": o["belongs"] == "yes", "score": float(o["score"]),
                        "cost": j.get("usage", {}).get("cost", np.nan)}
            except Exception as e:  # network / parsing: retry with backoff
                err = str(e)[:120]
                time.sleep(2 * (attempt + 1))
        return {"belongs": np.nan, "score": np.nan, "cost": np.nan, "error": err}

    with ThreadPoolExecutor(workers) as ex:
        return pd.DataFrame(list(ex.map(ask, prompts)))


def judge_decision_batched(topic_blocks, model, api_key, workers=16):
    """One /alpha/decisions request per (topic, chunk of candidates): the state holds the
    topic description and the numbered candidates, with one choice question per candidate.
    ``topic_blocks``: list of (description, [candidate texts]). Returns, per block, a list
    of (belongs, P(yes)) or (None, nan) on failure."""
    import requests

    def ask(block):
        desc, cands = block
        state = desc + "\n\n" + "\n\n".join(
            f'CANDIDATE {i + 1}:\n"""{c}"""' for i, c in enumerate(cands))
        qs = {f"c{i + 1}": {
            "type": "choice",
            "instructions": "A TOPIC of a topic model is described by some of its most "
                            "representative documents (and possibly keywords). Decide whether "
                            f"CANDIDATE {i + 1} is in the same topic as the representative "
                            "documents. Judge each candidate on its own.",
            "criteria": DECISION_QUESTION_DOCS["belongs"]["criteria"]} for i in range(len(cands))}
        for attempt in range(6):
            try:
                r = requests.post("https://openrouter.ai/api/alpha/decisions", timeout=120,
                                  headers={"Authorization": f"Bearer {api_key}"},
                                  json={"model": model, "state": state, "questions": qs})
                a = r.json()["answers"]
                return [(a[f"c{i + 1}"]["choice"] == "yes",
                         float(a[f"c{i + 1}"]["probabilities"]["yes"])) for i in range(len(cands))]
            except Exception:
                time.sleep(3 * (attempt + 1))
        return [(None, float("nan"))] * len(cands)

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(ask, topic_blocks))
