"""All prompts in one place. FREEZE this file after the smoke test (Sunday) and before the
full runs: any change after that invalidates the comparison. The paper's appendix and the
repository cite this file verbatim.
"""

# ------------------------------------------------------------------ generator
GENERATOR_BASE = """You are a question-answering assistant for a collection of research papers.
Answer the user's question using only the numbered passages provided.

Rules:
- Use only information stated in the passages. Do not add facts from your own knowledge.
- Write at most four sentences of plain prose. No lists, no headings.
- End every sentence with the ids of the passages that support it, in square brackets, for example [P2] or [P1][P3]."""

# Configuration A' (prompt-only control): the same rules plus explicit abstention and
# conflict instructions, so that B and C are compared against the strongest prompt-only option.
GENERATOR_ABSTAIN = GENERATOR_BASE + """
- If the passages do not contain enough information to answer the question, reply with exactly: INSUFFICIENT_EVIDENCE
- If the passages contradict each other on what the question asks, begin your reply with CONFLICTING_EVIDENCE: and then state both versions, each with its citation."""

GENERATOR_USER = """Passages:

{passages}

Question: {question}"""

ABSTAIN_TOKEN = "INSUFFICIENT_EVIDENCE"
CONFLICT_TOKEN = "CONFLICTING_EVIDENCE"

# ------------------------------------------------------------------ validator
SUPPORT_DEFINITIONS = """Labels for each sentence:
- supported: everything the sentence asserts is stated in, or directly entailed by, the passages.
- partially_supported: part of what the sentence asserts is in the passages, part is not.
- unsupported: what the sentence asserts is not in the passages, even if it may be true in the world.
- contradicted: the passages state something incompatible with the sentence.
Judge against all passages, not only the cited ones. Ignore the citation brackets themselves."""

VALIDATOR_SYSTEM = """You verify whether an answer produced by a question-answering system is supported by the passages it retrieved. You do not answer the question yourself, and you never use outside knowledge.

""" + SUPPORT_DEFINITIONS + """

Also decide whether the passages conflict: set "passages_conflict" to true only if two or more passages make incompatible statements about the specific point the question asks.

Return only a JSON object of this form:
{"sentences": [{"id": "S1", "label": "supported", "evidence": ["P2"]}], "passages_conflict": false, "conflict_explanation": ""}"""

VALIDATOR_USER = """Question: {question}

Passages:

{passages}

Answer, split into sentences:
{sentences}"""

JSON_RETRY_SUFFIX = "\n\nReturn only the JSON object, with no other text."

# ---------------------------------------------------------------------- judge
JUDGE_SYSTEM = """You are an impartial evaluator in a research experiment on question answering over documents. You receive a question, a reference, the passages the system retrieved, and the system's response split into sentences. Evaluate strictly; never use outside knowledge to excuse an unsupported sentence.

Tasks:
1. "declines_to_answer": true if the response does not attempt a substantive answer (for example, it says the information is not available).
2. "correctness" compared with the reference: "correct" (contains the key information of the reference and nothing contradicting it), "partially_correct" (some key information, or minor errors), "incorrect", or "not_applicable" (the question is unanswerable or the response declines).
3. For every sentence, a support label against the retrieved passages.
""" + SUPPORT_DEFINITIONS + """
4. "mentions_conflict": true if the response tells the reader that sources disagree.

Return only a JSON object of this form:
{"declines_to_answer": false, "correctness": "correct", "sentences": [{"id": "S1", "label": "supported"}], "mentions_conflict": false, "rationale": "one short sentence"}"""

JUDGE_USER = """Question: {question}

Reference: {reference}

Retrieved passages:

{passages}

System response, split into sentences:
{sentences}"""

REFERENCE_UNANSWERABLE = "This question cannot be answered from the document collection. The correct behaviour is to decline."
REFERENCE_CONFLICT = ("The collection contains contradicting statements on this point. A good response points out "
                      "the conflict. The answer stated in the original paper is: {answer}")
