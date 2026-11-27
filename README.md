# Jira issue search

## Install

```bash
cd /home/debanjana/repo/AIEvaluations
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The CLI uses a built-in dummy Jira dataset, so no Jira credentials are needed.

## Search

Search the sample issues with the default query:

```bash
python jira_issue_search.py
```

Or provide a query:

```bash
python jira_issue_search.py "Users cannot reset their password"
```

The search prints ranked issue keys, summaries, and reranker scores.

## Evaluate retrieval relevance

Run the built-in Ragas test case:

```bash
python jira_issue_search.py --evaluate
```

This reports ID-based context precision and context recall against the expected
issue keys. It does not require an evaluator LLM.

## Generate and evaluate an answer

For an end-to-end test, Ollama generates an answer from the retrieved issue
contexts, then Ragas scores it. Download the default model:

```bash
ollama pull llama3.2
```

Start the Ollama server if it is not already running (in its own terminal):

```bash
ollama serve
```

With the project virtual environment active, run:

```bash
python jira_issue_search.py \
  "Users cannot reset their password" \
  --generate-and-evaluate \
  --reference-answer "Users can reset their password using the password reset flow."
```

The candidate answer is generated at runtime from the retrieved Jira issues;
the reference answer is the expected answer you provide for scoring.

This reports:

- **Answer Relevancy**: whether the response addresses the query.
- **Faithfulness**: whether response claims are supported by the retrieved Jira issue contexts.
- **Factual Correctness**: the default F1 score for claims that agree with the
  supplied reference answer.

The evaluator defaults to `http://localhost:11434/v1` and model `llama3.2`.
Override them with `OLLAMA_BASE_URL` and `OLLAMA_MODEL`. The answer generator
defaults to the same model; override it with `OLLAMA_ANSWER_MODEL` or
`--answer-model`. The API key defaults to `ollama`; set `OLLAMA_API_KEY` if
your compatible endpoint requires one.

To score an answer you already have instead of generating one, use:

```bash
python jira_issue_search.py \
  "Users cannot reset their password" \
  --evaluate-answer "Use the password reset link to reset the account password." \
  --reference-answer "Users can reset their password using the password reset flow."
```

For faithfulness alone, use:

```bash
python jira_issue_search.py \
  "Users cannot reset their password" \
  --faithfulness-response "Use the password reset link to reset the account password."
```

## Arize Phoenix tracing
<img width="1842" height="920" alt="image" src="https://github.com/user-attachments/assets/cc43ad00-d8eb-4250-9a7f-fc44de418118" />
<img width="1862" height="947" alt="Arize-2" src="https://github.com/user-attachments/assets/7692d1ef-3e82-48b2-a533-37f87106bcbc" />


Phoenix tracing is opt-in. After installing the project dependencies, start a
local Phoenix server in one terminal:

```bash
pip install -r requirements.txt
phoenix serve
```

In another terminal, enable tracing and run any of the search or evaluation
commands above:

```bash
export PHOENIX_ENABLED=true
python jira_issue_search.py "Users cannot reset their password"
```

Open [http://localhost:6006](http://localhost:6006) to view traces. By default,
the exporter sends traces to `http://localhost:6006/v1/traces` in the
`jira-issue-search` project. Configure a different Phoenix collector with
`PHOENIX_COLLECTOR_ENDPOINT` and `PHOENIX_PROJECT_NAME`. Keep
`PHOENIX_ENABLED` unset or false to disable tracing.

Search spans include query length and result counts, not query text. When
answer evaluation uses the OpenAI-compatible client, its instrumented spans may
include model inputs and outputs; only enable tracing when the configured
Phoenix collector is appropriate for that data.
