"""LangSmith failure handling tests."""

from __future__ import annotations

from services.tracing_service import generation_trace


def test_langsmith_failure_does_not_stop_generation(monkeypatch):
    monkeypatch.setattr("services.tracing_service.LANGSMITH_TRACING", True)
    monkeypatch.setattr("services.tracing_service.LANGSMITH_API_KEY", "test-key")

    def boom(*args, **kwargs):
        raise RuntimeError("LangSmith unavailable")

    monkeypatch.setattr("services.tracing_service.configure_langsmith_environment", boom)
    with generation_trace("gen-1", "Rain") as trace_info:
        continued = True
    assert continued is True
    assert trace_info["trace_url"] == ""
    assert "unavailable" in trace_info["warning"].lower() or trace_info["warning"]


def test_tracing_disabled_returns_warning(monkeypatch):
    monkeypatch.setattr("services.tracing_service.tracing_configured", lambda: False)
    with generation_trace("gen-2", "Rain") as trace_info:
        assert trace_info["trace_id"] == ""
        assert trace_info["warning"]
