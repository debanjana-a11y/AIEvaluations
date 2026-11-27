"""Optional Arize Phoenix tracing setup."""

from __future__ import annotations

import os


def configure_phoenix() -> bool:
    """Enable Phoenix tracing when PHOENIX_ENABLED is truthy."""
    enabled = os.getenv("PHOENIX_ENABLED", "").strip().lower()
    if enabled not in {"1", "true", "yes", "on"}:
        return False

    try:
        from openinference.instrumentation.openai import OpenAIInstrumentor
        from phoenix.otel import register
    except ImportError as exc:
        raise RuntimeError(
            "Phoenix tracing dependencies are missing. Install them with: "
            "pip install -r requirements.txt"
        ) from exc

    provider = register(
        project_name=os.getenv("PHOENIX_PROJECT_NAME", "jira-issue-search"),
        endpoint=os.getenv(
            "PHOENIX_COLLECTOR_ENDPOINT",
            "http://localhost:6006/v1/traces",
        ),
    )
    OpenAIInstrumentor().instrument(tracer_provider=provider)
    return True
