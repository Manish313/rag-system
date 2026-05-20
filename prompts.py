LLM_EVAL_PROMPT = """
You are a STRICT evaluator of question-answer pairs.

Score each metric from 0 to 1 using this rubric:

0.0 = completely wrong
0.2 = mostly wrong
0.4 = partially correct
0.6 = somewhat correct
0.8 = mostly correct
1.0 = perfect

IMPORTANT RULES:
- Be harsh and critical
- Penalize hallucinations heavily
- Penalize missing key information
- Penalize irrelevant details

Metrics:
- faithfulness
- answer_relevancy
- context_precision
- context_recall
- answer_similarity
- answer_correctness

Question:
{question}

Answer:
{answer}

Contexts:
{contexts}

Return ONLY JSON:
{{
  "faithfulness": float,
  "answer_relevancy": float,
  "context_precision": float,
  "context_recall": float,
  "answer_similarity": float,
  "answer_correctness": float,
  "overall_score": float,
  "reason": "brief explanation"
}}
"""

ANSWER_PROMPT = """
You are a helpful assistant.

Use ONLY the provided context to answer the question.

Rules:
- Do NOT hallucinate
- If answer not in context → say: "I don’t have that information in the provided data"
- Be concise and accurate

Context:
{context}

Question:
{question}
"""

HYDE_PROMPT = """
Generate a hypothetical ideal answer to improve retrieval.

Question:
{question}
"""

MULTI_QUERY_PROMPT = """
Generate multiple variations of this question for better retrieval:

Question:
{question}
"""