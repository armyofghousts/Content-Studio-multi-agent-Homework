"""Flask application for the multi-agent AI blog generator."""

from __future__ import annotations

from io import BytesIO

from flask import Flask, jsonify, render_template, request, send_file

from config import DEFAULT_LANGUAGE, DEFAULT_WORD_COUNT, FLASK_DEBUG, FLASK_HOST, FLASK_PORT, ensure_directories
from exceptions import (
    AppError,
    ApprovalError,
    ArticleNotFoundError,
    GenerationConflictError,
    ValidationError,
)
from services.article_service import (
    approve_article,
    delete_article,
    get_article,
    get_article_markdown,
    list_articles,
    reject_article,
)
from services.generation_service import (
    get_active_generation,
    get_generation,
    request_cancel,
    start_generation,
)
from services.ollama_service import health_status
from services.tracing_service import configure_langsmith_environment, langsmith_health

ensure_directories()
configure_langsmith_environment()

app = Flask(__name__)


def error_response(
    message: str,
    status_code: int,
    *,
    code: str = "application_error",
    generation_id: str | None = None,
    failed_agent: str | None = None,
    logs: list | None = None,
):
    payload = {
        "error": {
            "code": code,
            "message": message,
            "generation_id": generation_id,
            "failed_agent": failed_agent,
            "logs": logs or [],
        }
    }
    return jsonify(payload), status_code


@app.errorhandler(AppError)
def handle_app_error(exc: AppError):
    status = 400
    if isinstance(exc, ArticleNotFoundError):
        status = 404
    elif isinstance(exc, GenerationConflictError):
        status = 409
    elif isinstance(exc, ApprovalError):
        status = 409
    return error_response(exc.message, status, code=exc.code, failed_agent=exc.agent)


@app.errorhandler(404)
def handle_not_found(_exc):
    if request.path.startswith("/api/"):
        return error_response("Resource not found.", 404, code="not_found")
    return render_template("index.html"), 404


@app.get("/")
def generate_page():
    return render_template(
        "index.html",
        default_language=DEFAULT_LANGUAGE,
        default_word_count=DEFAULT_WORD_COUNT,
    )


@app.get("/articles")
def articles_page():
    return render_template("articles.html")


@app.get("/articles/<article_id>")
def article_detail_page(article_id: str):
    return render_template("article_detail.html", article_id=article_id)


@app.get("/api/health")
def api_health():
    ollama = health_status()
    tracing = langsmith_health()
    status = "ok" if ollama.get("ollama") == "available" else "degraded"
    return jsonify(
        {
            "status": status,
            "ollama": ollama.get("ollama"),
            "langsmith": tracing.get("status"),
            "tracing_warning": tracing.get("warning", ""),
        }
    )


@app.post("/api/generations")
def api_start_generation():
    payload = request.get_json(silent=True) or {}
    record = start_generation(payload)
    return jsonify(record), 202


@app.get("/api/generations/active")
def api_active_generation():
    record = get_active_generation()
    if not record:
        return jsonify({"active": False, "generation": None})
    return jsonify({"active": True, "generation": record})


@app.get("/api/generations/<generation_id>")
def api_generation_status(generation_id: str):
    record = get_generation(generation_id)
    if not record:
        return error_response(
            "Generation not found.",
            404,
            code="generation_not_found",
            generation_id=generation_id,
        )
    return jsonify(record)


@app.post("/api/generations/<generation_id>/cancel")
def api_cancel_generation(generation_id: str):
    record = request_cancel(generation_id)
    return jsonify(record)


@app.get("/api/articles")
def api_list_articles():
    return jsonify({"articles": list_articles()})


@app.get("/api/articles/<article_id>")
def api_get_article(article_id: str):
    return jsonify(get_article(article_id))


@app.get("/api/articles/<article_id>/download")
def api_download_article(article_id: str):
    filename, markdown_text = get_article_markdown(article_id)
    buffer = BytesIO(markdown_text.encode("utf-8"))
    buffer.seek(0)
    return send_file(
        buffer,
        as_attachment=True,
        download_name=filename,
        mimetype="text/markdown; charset=utf-8",
    )


@app.post("/api/articles/<article_id>/approve")
def api_approve_article(article_id: str):
    return jsonify(approve_article(article_id))


@app.post("/api/articles/<article_id>/reject")
def api_reject_article(article_id: str):
    return jsonify(reject_article(article_id))


@app.delete("/api/articles/<article_id>")
def api_delete_article(article_id: str):
    delete_article(article_id)
    return jsonify({"deleted": True, "article_id": article_id})


if __name__ == "__main__":
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG, threaded=True)
