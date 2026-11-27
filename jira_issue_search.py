"""Hybrid Jira issue search over an in-memory dummy dataset."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Sequence, TypedDict

import numpy as np


class JiraSearchResult(TypedDict):
    key: str
    summary: str
    rerank_score: float


class JiraSearchTestCase(TypedDict):
    query: str
    expected_keys: list[str]


@dataclass(frozen=True)
class JiraIssue:
    key: str
    summary: str
    description: str
    comments: list[str]


def build_dummy_issues() -> list[JiraIssue]:
    topics = [
        (
            "authentication",
            ["password reset", "single sign-on", "multi-factor login", "session timeout", "account lockout"],
            "login",
        ),
        (
            "billing",
            ["invoice download", "duplicate charge", "payment retry", "tax calculation", "subscription renewal"],
            "payment",
        ),
        (
            "notifications",
            ["email alert", "push notification", "digest schedule", "delivery status", "notification settings"],
            "notification",
        ),
        (
            "search",
            ["search filters", "empty results", "sort order", "saved search", "index refresh"],
            "search",
        ),
        (
            "dashboard",
            ["loading widget", "stale chart", "date range", "dashboard layout", "missing metric"],
            "dashboard",
        ),
        (
            "export",
            ["CSV export", "PDF report", "large data export", "export encoding", "scheduled report"],
            "export",
        ),
        (
            "permissions",
            ["role assignment", "access denied", "team permissions", "admin visibility", "invitation access"],
            "permission",
        ),
        (
            "mobile",
            ["mobile sign-in", "screen rotation", "offline changes", "small screen layout", "app crash"],
            "mobile app",
        ),
        (
            "performance",
            ["slow page load", "API timeout", "memory usage", "database latency", "background job delay"],
            "performance",
        ),
        (
            "integrations",
            ["webhook retry", "CRM sync", "API token expiry", "calendar connection", "duplicate events"],
            "integration",
        ),
    ]
    impact = ["intermittently fails", "returns an unexpected result", "takes too long", "is not saved", "shows an error"]

    issues: list[JiraIssue] = []
    for topic_index, (topic, features, area) in enumerate(topics):
        for variant, feature in enumerate(features):
            key = f"DEMO-{1000 + len(issues)}"
            symptom = impact[(topic_index + variant) % len(impact)]
            summary = f"{feature.title()} {symptom}"
            description = (
                f"Users report that {feature} {symptom} in the {area} workflow. "
                f"The issue is most noticeable when handling {topic} tasks. "
                "Expected behavior is a reliable result with a clear status message."
            )
            comments = [
                f"Reproduced in the {area} workflow; the {feature} problem occurs after a recent update.",
                f"Logs show the {topic} request completes slowly or reports an unexpected state.",
            ]
            issues.append(JiraIssue(key, summary, description, comments))
    return issues


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class JiraIssueSearch:
    def __init__(
        self,
        issues: Sequence[JiraIssue],
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ) -> None:
        if not issues:
            raise ValueError("At least one Jira issue is required.")
        try:
            from sentence_transformers import CrossEncoder, SentenceTransformer
            from rank_bm25 import BM25Okapi
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependencies. Install them with: pip install -r requirements.txt"
            ) from exc

        self.issues = list(issues)
        self.issue_by_key = {issue.key: issue for issue in self.issues}
        self.encoder = SentenceTransformer(embedding_model, device="cpu")
        self.reranker = CrossEncoder(reranker_model, device="cpu")

        issue_texts = [f"{issue.summary}. {issue.description}" for issue in self.issues]
        comment_texts = [
            comment
            for issue in self.issues
            for comment in issue.comments
        ]
        self.comment_texts = comment_texts
        self.comment_issue_keys = [
            issue.key for issue in self.issues for _ in issue.comments
        ]
        if not comment_texts:
            raise ValueError("At least one Jira comment is required for comment search.")

        # Both embedding indexes stay as NumPy arrays in memory; no vector database is used.
        self.issue_vectors = np.asarray(
            self.encoder.encode(issue_texts, convert_to_numpy=True, normalize_embeddings=True),
            dtype=np.float32,
        )
        self.comment_vectors = np.asarray(
            self.encoder.encode(comment_texts, convert_to_numpy=True, normalize_embeddings=True),
            dtype=np.float32,
        )
        self.bm25 = BM25Okapi(
            [
                tokenize(f"{issue.summary} {issue.description} {' '.join(issue.comments)}")
                for issue in self.issues
            ]
        )

    @staticmethod
    def _top_issue_scores(
        similarities: np.ndarray,
        issue_keys: Sequence[str],
        limit: int,
    ) -> dict[str, tuple[float, int]]:
        """Returns {issue_key: (best_score, best_row_index)}."""
        ranked_rows = np.argsort(-similarities, kind="stable")[:limit]
        scores: dict[str, tuple[float, int]] = {}
        for row in ranked_rows:
            row_idx = int(row)
            key = issue_keys[row_idx]
            score = float(similarities[row_idx])
            if key not in scores or score > scores[key][0]:
                scores[key] = (score, row_idx)
        return scores

    def _build_rerank_doc(self, key: str, best_comment_idx: int | None) -> str:
        issue = self.issue_by_key[key]
        parts = [issue.summary]
        if issue.description:
            parts.append(issue.description)
        if best_comment_idx is not None:
            parts.append(f"Relevant comment: {self.comment_texts[best_comment_idx]}")
        return ". ".join(parts)

    def search(
        self,
        query: str,
        candidate_k: int = 20,
        top_k: int = 10,
    ) -> list[JiraSearchResult]:
        from opentelemetry import trace

        with trace.get_tracer("jira-issue-search").start_as_current_span(
            "jira.search"
        ) as span:
            span.set_attribute("search.query_length", len(query))
            span.set_attribute("search.candidate_k", candidate_k)
            span.set_attribute("search.top_k", top_k)
            results = self._search(query, candidate_k, top_k)
            span.set_attribute("search.result_count", len(results))
            return results

    def _search(
        self,
        query: str,
        candidate_k: int,
        top_k: int,
    ) -> list[JiraSearchResult]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if candidate_k < 1 or top_k < 1:
            raise ValueError("candidate_k and top_k must be positive.")

        query_vector = np.asarray(
            self.encoder.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
            ),
            dtype=np.float32,
        )[0]

        issue_similarities = self.issue_vectors @ query_vector
        comment_similarities = self.comment_vectors @ query_vector
        issue_keys = [issue.key for issue in self.issues]

        sd_hits = self._top_issue_scores(issue_similarities, issue_keys, candidate_k)
        comment_hits = self._top_issue_scores(
            comment_similarities, self.comment_issue_keys, candidate_k
        )

        semantic_scores = {
            key: max(
                sd_hits[key][0] if key in sd_hits else float("-inf"),
                comment_hits[key][0] if key in comment_hits else float("-inf"),
            )
            for key in sd_hits.keys() | comment_hits.keys()
        }
        semantic_candidates = sorted(
            semantic_scores,
            key=lambda key: (-semantic_scores[key], key),
        )[:candidate_k]

        bm25_scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)
        bm25_rows = np.argsort(-bm25_scores, kind="stable")[:candidate_k]
        bm25_candidates = [self.issues[int(row)].key for row in bm25_rows]

        candidate_keys = list(dict.fromkeys(semantic_candidates + bm25_candidates))
        pairs = [
            (
                query,
                self._build_rerank_doc(
                    key,
                    comment_hits[key][1] if key in comment_hits else None,
                ),
            )
            for key in candidate_keys
        ]

        rerank_logits = np.asarray(self.reranker.predict(pairs), dtype=np.float64).reshape(-1)
        rerank_scores = np.exp(-np.logaddexp(0.0, -rerank_logits))
        ranked = sorted(
            zip(candidate_keys, rerank_scores, strict=True),
            key=lambda result: (-float(result[1]), result[0]),
        )[:top_k]

        return [
            {
                "key": key,
                "summary": self.issue_by_key[key].summary,
                "rerank_score": float(score),
            }
            for key, score in ranked
        ]


DEFAULT_TEST_CASES: list[JiraSearchTestCase] = [
    {
        "query": "Users cannot reset their password",
        "expected_keys": ["DEMO-1000"],
    },
]


async def evaluate_jira_search(
    searcher: JiraIssueSearch,
    cases: Sequence[JiraSearchTestCase],
    top_k: int = 5,
    rerank_score_threshold: float = 0.5,
) -> None:
    try:
        from ragas import SingleTurnSample
        from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall
    except ImportError as exc:
        raise RuntimeError(
            "Ragas is required for evaluation. Install it with: pip install -r requirements.txt"
        ) from exc

    precision_metric = IDBasedContextPrecision()
    recall_metric = IDBasedContextRecall()

    for case in cases:
        results = searcher.search(case["query"], top_k=top_k)
        retrieved_keys = [
            result["key"]
            for result in results
            if result["rerank_score"] >= rerank_score_threshold
        ]
        sample = SingleTurnSample(
            retrieved_context_ids=retrieved_keys,
            reference_context_ids=case["expected_keys"],
        )

        precision = await precision_metric.single_turn_ascore(sample)
        recall = await recall_metric.single_turn_ascore(sample)

        print(f"Query: {case['query']}")
        print(f"  Retrieved: {retrieved_keys} | Expected: {case['expected_keys']}")
        print(f"  Context Precision: {precision:.2f} | Context Recall: {recall:.2f}\n")


def _get_retrieved_contexts(
    searcher: JiraIssueSearch,
    query: str,
    top_k: int,
    rerank_score_threshold: float,
) -> tuple[list[JiraSearchResult], list[str]]:
    results = searcher.search(query, top_k=top_k)
    relevant_results = [
        result
        for result in results
        if result["rerank_score"] >= rerank_score_threshold
    ]
    if not relevant_results:
        raise ValueError(
            "No Jira issues met the rerank-score threshold; answer evaluation cannot be performed."
        )

    retrieved_contexts = [
        f"{result['key']}: {result['summary']}. "
        f"{searcher.issue_by_key[result['key']].description}"
        for result in relevant_results
    ]
    return results, retrieved_contexts


async def _score_jira_answer(
    query: str,
    response: str,
    reference_answer: str,
    retrieved_contexts: list[str],
    encoder: Any,
    evaluator_llm: Any,
) -> dict[str, float]:
    if not response.strip():
        raise ValueError("Response cannot be empty.")
    if not reference_answer.strip():
        raise ValueError("Reference answer cannot be empty.")

    try:
        from ragas import SingleTurnSample
        from ragas.embeddings.base import BaseRagasEmbeddings
        from ragas.metrics import AnswerRelevancy, FactualCorrectness, Faithfulness
    except ImportError as exc:
        raise RuntimeError(
            "Ragas is required for evaluation. Install it with: pip install -r requirements.txt"
        ) from exc

    class SearcherEmbeddings(BaseRagasEmbeddings):
        def __init__(self, encoder: Any) -> None:
            super().__init__()
            self.encoder = encoder

        def embed_query(self, text: str) -> list[float]:
            return self.embed_documents([text])[0]

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            vectors = self.encoder.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
            )
            return np.asarray(vectors).tolist()

        async def aembed_query(self, text: str) -> list[float]:
            return self.embed_query(text)

        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            return self.embed_documents(texts)

    sample = SingleTurnSample(
        user_input=query,
        response=response,
        reference=reference_answer,
        retrieved_contexts=retrieved_contexts,
    )
    metrics = {
        "Answer Relevancy": AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=SearcherEmbeddings(encoder),
        ),
        "Faithfulness": Faithfulness(llm=evaluator_llm),
        "Factual Correctness": FactualCorrectness(llm=evaluator_llm),
    }

    scores: dict[str, float] = {}
    for name, metric in metrics.items():
        scores[name] = float(await metric.single_turn_ascore(sample))

    print(f"Query: {query}")
    print(f"Answer: {response}")
    for name, score in scores.items():
        print(f"{name}: {score:.2f}")
    return scores


async def evaluate_jira_answer(
    searcher: JiraIssueSearch,
    query: str,
    response: str,
    reference_answer: str,
    evaluator_llm: Any,
    top_k: int = 5,
    rerank_score_threshold: float = 0.5,
) -> dict[str, float]:
    _, retrieved_contexts = _get_retrieved_contexts(
        searcher, query, top_k, rerank_score_threshold
    )
    return await _score_jira_answer(
        query,
        response,
        reference_answer,
        retrieved_contexts,
        searcher.encoder,
        evaluator_llm,
    )


async def generate_jira_answer(
    query: str,
    retrieved_contexts: list[str],
    client: Any,
    model: str,
) -> str:
    completion = await client.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the user's Jira support question using only the "
                    "retrieved issue context. If the context does not contain "
                    "the answer, say that the available issues do not provide "
                    "enough information. Do not invent details."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{query}\n\nRetrieved Jira issues:\n"
                    + "\n\n".join(retrieved_contexts)
                ),
            },
        ],
    )
    if not completion.choices:
        raise RuntimeError("The answer model returned no choices.")
    answer = completion.choices[0].message.content
    if not answer or not answer.strip():
        raise RuntimeError("The answer model returned an empty answer.")
    return answer.strip()


async def generate_and_evaluate_jira_answer(
    searcher: JiraIssueSearch,
    query: str,
    reference_answer: str,
    answer_client: Any,
    answer_model: str,
    evaluator_llm: Any,
    top_k: int = 5,
    rerank_score_threshold: float = 0.5,
) -> dict[str, float]:
    _, retrieved_contexts = _get_retrieved_contexts(
        searcher, query, top_k, rerank_score_threshold
    )
    answer = await generate_jira_answer(
        query, retrieved_contexts, answer_client, answer_model
    )
    return await _score_jira_answer(
        query,
        answer,
        reference_answer,
        retrieved_contexts,
        searcher.encoder,
        evaluator_llm,
    )


async def evaluate_jira_faithfulness(
    searcher: JiraIssueSearch,
    query: str,
    response: str,
    evaluator_llm: Any,
    top_k: int = 5,
    rerank_score_threshold: float = 0.5,
) -> float:
    if not response.strip():
        raise ValueError("Response cannot be empty.")

    try:
        from ragas import SingleTurnSample
        from ragas.metrics import Faithfulness
    except ImportError as exc:
        raise RuntimeError(
            "Ragas is required for evaluation. Install it with: pip install -r requirements.txt"
        ) from exc

    _, retrieved_contexts = _get_retrieved_contexts(
        searcher, query, top_k, rerank_score_threshold
    )
    print(f"Retrieved contexts for faithfulness evaluation: {retrieved_contexts}")
    sample = SingleTurnSample(
        user_input=query,
        response=response,
        retrieved_contexts=retrieved_contexts,
    )
    metric = Faithfulness(llm=evaluator_llm)
    score = await metric.single_turn_ascore(sample)

    print(f"Query: {query}")
    print(f"Response: {response}")
    print(f"Faithfulness: {score:.2f}\n")
    return float(score)


def main() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError as exc:
        raise RuntimeError(
            "python-dotenv is required to load .env settings. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc

    load_dotenv()
    parser = argparse.ArgumentParser(description="Search 50 sample Jira issues.")
    parser.add_argument(
        "query",
        nargs="?",
        default="Users cannot reset their password and sign in",
        help="Natural-language issue description to search for.",
    )
    parser.add_argument("--candidate-k", type=int, default=20)
    parser.add_argument("--top-k", type=int, default=10)
    evaluation_modes = parser.add_mutually_exclusive_group()
    evaluation_modes.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate search quality with the built-in Ragas test cases.",
    )
    evaluation_modes.add_argument(
        "--faithfulness-response",
        help="Evaluate this answer against the Jira issues retrieved for the query.",
    )
    evaluation_modes.add_argument(
        "--evaluate-answer",
        help="Evaluate an answer for relevance, faithfulness, and factual correctness.",
    )
    evaluation_modes.add_argument(
        "--generate-and-evaluate",
        action="store_true",
        help="Generate an answer from retrieved issues, then evaluate it against a reference.",
    )
    parser.add_argument(
        "--reference-answer",
        help="Expected answer used for factual correctness with answer evaluation.",
    )
    parser.add_argument(
        "--answer-model",
        default=os.getenv(
            "OLLAMA_ANSWER_MODEL",
            os.getenv("OLLAMA_MODEL", "llama3.2"),
        ),
        help="Ollama model used to generate answers with --generate-and-evaluate.",
    )
    parser.add_argument(
        "--evaluator-model",
        default=os.getenv("OLLAMA_MODEL", "llama3.2"),
        help="Ollama model used by Ragas to judge evaluation metrics.",
    )
    parser.add_argument(
        "--evaluator-base-url",
        default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
        help="Ollama OpenAI-compatible API endpoint.",
    )
    parser.add_argument(
        "--evaluation-top-k",
        type=int,
        default=5,
        help="Number of search results to evaluate per test case.",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.5,
        help="Minimum rerank score to include in evaluation results.",
    )
    parser.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
    )
    parser.add_argument(
        "--reranker-model",
        default="cross-encoder/ms-marco-MiniLM-L-6-v2",
    )
    args = parser.parse_args()

    if (
        args.evaluate_answer is not None or args.generate_and_evaluate
    ) and not (
        args.reference_answer and args.reference_answer.strip()
    ):
        parser.error(
            "--reference-answer is required for answer evaluation and must not be empty"
        )
    if (
        args.reference_answer is not None
        and args.evaluate_answer is None
        and not args.generate_and_evaluate
    ):
        parser.error(
            "--reference-answer can only be used with --evaluate-answer "
            "or --generate-and-evaluate"
        )

    from phoenix_tracing import configure_phoenix

    configure_phoenix()

    issues = build_dummy_issues()
    searcher = JiraIssueSearch(
        issues,
        embedding_model=args.embedding_model,
        reranker_model=args.reranker_model,
    )
    if (
        args.faithfulness_response is not None
        or args.evaluate_answer is not None
        or args.generate_and_evaluate
    ):
        try:
            from instructor import Mode
            from openai import AsyncOpenAI
            from ragas.llms import llm_factory
        except ImportError as exc:
            raise RuntimeError(
                "Instructor, OpenAI, and Ragas are required for answer evaluation. "
                "Install them with: pip install -r requirements.txt"
            ) from exc

        evaluator_base_url = args.evaluator_base_url.rstrip("/")
        if not evaluator_base_url.endswith("/v1"):
            evaluator_base_url = f"{evaluator_base_url}/v1"

        ollama_client = AsyncOpenAI(
            base_url=evaluator_base_url,
            api_key=os.getenv("OLLAMA_API_KEY", "ollama"),
        )
        evaluator_llm = llm_factory(
            args.evaluator_model,
            provider="ollama",
            client=ollama_client,
            mode=Mode.MD_JSON,
        )
        if args.generate_and_evaluate:
            asyncio.run(
                generate_and_evaluate_jira_answer(
                    searcher,
                    args.query,
                    args.reference_answer,
                    ollama_client,
                    args.answer_model,
                    evaluator_llm,
                    top_k=args.evaluation_top_k,
                    rerank_score_threshold=args.score_threshold,
                )
            )
        elif args.evaluate_answer is not None:
            asyncio.run(
                evaluate_jira_answer(
                    searcher,
                    args.query,
                    args.evaluate_answer,
                    args.reference_answer,
                    evaluator_llm,
                    top_k=args.evaluation_top_k,
                    rerank_score_threshold=args.score_threshold,
                )
            )
        else:
            asyncio.run(
                evaluate_jira_faithfulness(
                    searcher,
                    args.query,
                    args.faithfulness_response,
                    evaluator_llm,
                    top_k=args.evaluation_top_k,
                    rerank_score_threshold=args.score_threshold,
                )
            )
    elif args.evaluate:
        asyncio.run(
            evaluate_jira_search(
                searcher,
                DEFAULT_TEST_CASES,
                top_k=args.evaluation_top_k,
                rerank_score_threshold=args.score_threshold,
            )
        )
    else:
        print(
            json.dumps(
                searcher.search(args.query, args.candidate_k, args.top_k),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
