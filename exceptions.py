"""Application-specific exceptions."""

from __future__ import annotations


class AppError(Exception):
    """Base error with a stable machine-readable code."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "application_error",
        agent: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.agent = agent


class ValidationError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="validation_error")


class OllamaUnavailableError(AppError):
    def __init__(self, message: str = "Ollama is unavailable.") -> None:
        super().__init__(message, code="ollama_unavailable")


class MissingModelError(AppError):
    def __init__(self, model_name: str) -> None:
        super().__init__(
            f"Required Ollama model is missing: {model_name}",
            code="missing_model",
        )
        self.model_name = model_name


class ModelRequestError(AppError):
    def __init__(self, message: str, agent: str | None = None) -> None:
        super().__init__(message, code="model_request_failure", agent=agent)


class StructuredOutputError(AppError):
    def __init__(self, message: str, agent: str | None = None) -> None:
        super().__init__(message, code="invalid_structured_output", agent=agent)


class SearchError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="web_search_failure", agent="researcher")


class InsufficientSourcesError(AppError):
    def __init__(self, valid_count: int, minimum: int) -> None:
        super().__init__(
            (
                f"Insufficient research sources: found {valid_count} valid "
                f"source(s), but at least {minimum} are required."
            ),
            code="insufficient_research_sources",
            agent="researcher",
        )


class HttpRequestError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="http_request_failure", agent="researcher")


class ContextLengthError(AppError):
    def __init__(self, message: str, agent: str | None = None) -> None:
        super().__init__(message, code="context_length_problem", agent=agent)


class FactCheckFailedError(AppError):
    def __init__(self, message: str = "Fact-checking failed.") -> None:
        super().__init__(message, code="failed_fact_checking", agent="fact_checker")


class RevisionLimitError(AppError):
    def __init__(self, message: str = "Revision limit exceeded.") -> None:
        super().__init__(
            message, code="revision_limit_exceeded", agent="fact_checker"
        )


class FilesystemError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="filesystem_error")


class GenerationConflictError(AppError):
    def __init__(
        self, message: str = "Another generation is already running."
    ) -> None:
        super().__init__(message, code="generation_conflict")


class GenerationCancelledError(AppError):
    def __init__(self, message: str = "Generation was cancelled.") -> None:
        super().__init__(message, code="generation_cancelled")


class ArticleNotFoundError(AppError):
    def __init__(self, article_id: str) -> None:
        super().__init__(
            f"Article not found: {article_id}",
            code="article_not_found",
        )


class ApprovalError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="approval_error")


class EditorError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="editor_failed", agent="editor")


class WriterError(AppError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="writer_failed", agent="writer")
