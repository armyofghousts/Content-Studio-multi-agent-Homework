# AI Blog Generator

A local multi-agent application that turns one topic into a researched, fact-checked, edited, SEO-ready Markdown article. Six specialized agents run through LangGraph, all language models run locally in Ollama, and every successful article waits for human approval before it is marked Published.

## Features

- General-topic article generation with configurable language, length, target audience, and writing style
- Real web research with source download and extraction
- Six specialized agents: Researcher, Outliner, Writer, Fact-checker, Editor, SEO
- LangGraph orchestration with conditional routing and a revision loop
- Article body length is aimed at the selected word count and accepted within 15% of that target
- Shared typed pipeline state and Pydantic-validated structured outputs
- LangSmith tracing for observability
- Background generation, progress polling, and cooperative cancellation
- Local article library with approve, reject, download, and delete actions
- Permanent dark mode throughout the application
- Article detail view with Article and Technical details tabs

## Technology stack

- Backend: Python, Flask, LangGraph, LangChain, LangChain Ollama, Pydantic, LangSmith
- Research: DDGS, Requests, BeautifulSoup4
- Frontend: HTML, CSS, Vanilla JavaScript, Flask templates
- Storage: local filesystem
- Testing: Pytest

No paid LLM APIs, databases, authentication, Docker, or external publishing platforms are used.

## Windows installation

1. Open PowerShell in the project folder.
2. Create and activate a virtual environment if needed:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```powershell
pip install -r requirements.txt
```

4. Confirm Ollama is running and the required models are already available:

```powershell
ollama list
```

Required models:

- `qwen3:8b`
- `qwen3:4b`
- `gemma3:12b`
- `qwen3:14b`

Do not download additional models unless you intend to change the configured model names.

## Environment configuration

Copy `.env.example` to `.env` only if you are creating a new environment. If `.env` already exists, keep the working values.

Important settings:

- `OLLAMA_BASE_URL`
- Agent model names and optional temperatures
- `LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_ENDPOINT`
- Research limits such as `MIN_VALID_SOURCES` and `MAX_VALID_SOURCES`
- `MAX_REVISIONS` and `MODEL_CONTEXT_LENGTH`

Never commit `.env` or share API keys.

## Start the application

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000).

## Generation options

The generation form accepts:

- **Language:** English or Czech
- **Article length:** 500, 1000, 1500, or 2000 words. The finished body may fall within 15% of the selected target.
- **Target audience:** General audience, Beginners, or Experts
- **Writing style:** Informative, Professional, Casual, or Storytelling

These choices are passed to the Outliner, Writer, and Editor. They do not change search, fact-checking, or SEO.

## Architecture

```mermaid
flowchart LR
    UI[Flask UI] --> API[Flask API]
    API --> GEN[Generation service]
    GEN --> GRAPH[LangGraph pipeline]
    GRAPH --> AGENTS[Six local agents]
    AGENTS --> OLLAMA[Ollama]
    GRAPH --> SEARCH[DDGS + Requests + BeautifulSoup]
    GRAPH --> STORE[articles/ filesystem]
    GRAPH --> TRACE[LangSmith]
```

The Flask server starts generation in a background thread. The browser polls `/api/generations/{id}` for real status, logs, and agent outputs. Only one generation can run at a time.

## LangGraph workflow

```mermaid
flowchart TD
    START([START]) --> R[Researcher]
    R --> O[Outliner]
    O --> W[Writer]
    W --> F[Fact-checker]
    F -->|failed and revisions remain| W
    F -->|passed| E[Editor]
    E --> FF[Final Fact-checker]
    FF -->|failed and revisions remain| W
    FF -->|passed| S[SEO]
    S --> SAVE[Save article]
    SAVE --> PENDING[Pending human approval]
    PENDING --> ENDNODE([END])
    F -->|revision limit exceeded| FAIL[Failed verification]
    FF -->|revision limit exceeded| FAIL
    FAIL --> ENDNODE
    R -->|cancelled or error| STOP[Cancelled or failed]
    STOP --> ENDNODE
```

The final Fact-checker reuses the same Fact-checker agent. It is a second graph node, not a seventh agent.

## Why LangGraph

LangGraph was chosen instead of n8n because the pipeline needs explicit Python control over each step. The workflow keeps shared typed state between agents, uses conditional routing for cancellation, failure, and fact-check revision loops, and integrates directly with local Ollama models and LangSmith. Individual nodes, routers, and services can also be tested automatically without a visual workflow runtime.

## Agent responsibilities

| Agent | Model | Temperature | Role |
|---|---|---:|---|
| Researcher | qwen3:8b | 0.1 | Search, download, extract, and structure sources |
| Outliner | qwen3:4b | 0.3 | Build a sourced article plan |
| Writer | gemma3:12b | 0.7 | Write and revise sections in Markdown |
| Fact-checker | qwen3:14b | 0.0 | Verify claims against source content |
| Editor | gemma3:12b | 0.3 | Improve style while preserving facts and citations |
| SEO | qwen3:4b | 0.2 | Generate metadata after final verification |

Model names, temperatures, and the 8192-token context length are configurable. Only one model request runs at a time, and the previous model is unloaded when the next agent needs a different model.

## Model choices and rationale

- **qwen3:8b** is used for research because it can plan queries and extract findings with low temperature.
- **qwen3:4b** is used for outlining and SEO because those tasks are structured and smaller.
- **gemma3:12b** is used for writing and editing because longer prose benefits from a stronger generation model.
- **qwen3:14b** is used for fact-checking because verification needs the most careful comparison against source text.

## Shared state

The LangGraph state stores generation inputs, research sources, outline, draft sections, fact-check results, revision counters, SEO metadata, progress, errors, cancellation status, and LangSmith identifiers. Nested structured data is validated with Pydantic and stored in serializable dictionaries. Secrets are never placed in pipeline state.

## Research

The Researcher uses the original topic as the first search query and runs at most three distinct queries. Failed or empty DDGS searches are retried. Successful query results are stored in a local cache for 24 hours. Search snippets are not treated as evidence: each candidate page must be downloaded, extracted, and checked for relevance and reliability before it can be used. Research downloads accept public HTTPS pages only.

## Article detail view

The article page has two tabs:

- **Article** shows the title and body. Inline source citations are hidden in the browser view. Ordinary hyperlinks remain visible. One Sources section is shown at the end of the article.
- **Technical details** shows SEO title, meta description, slug, keywords, tags, body word count, creation date, approval status, fact-check summary with expandable details, and the LangSmith trace when one is available.

Citation hiding applies only to the rendered page. Downloaded Markdown keeps the original inline citations and Sources section.

## Fact-checking and revision loop

The Fact-checker classifies claims as supported, unsupported, or contradicted. A citation is not treated as proof; the source content must support the claim. If verification fails and revisions remain, the Writer rewrites the affected sections and the Fact-checker runs again. After editing, the same Fact-checker performs final verification. If the article still cannot pass within the revision limit, the pipeline stops and the article is not saved as successful.

## LangSmith integration

When tracing is configured, each generation creates one parent trace with nested agent, search, and model operations. The application stores the real trace ID and URL when LangSmith returns them. If LangSmith is unavailable, local generation continues and the UI shows a tracing warning. LangSmith is used only for observability.

## Human approval workflow

Every saved article starts as **Pending Approval**. A person can then:

- Approve and Publish, which updates the local status only
- Reject the article, which keeps it in the library until deletion
- Delete the article after confirmation

Unverified articles cannot be approved or published. Nothing is posted to external websites.

## Local storage structure

```text
articles/
    unique-article-id/
        article.md
        metadata.json
        sources.json
        review.json
logs/
    generation-id.json
```

Failed or cancelled generations do not create successful article directories. Before saving, valid `[S1]` citations are converted into Markdown links and a Sources section is appended.

## Testing

Automated tests mock Ollama, web search, and LangSmith. They do not require live model calls. The current suite contains 122 tests.

```powershell
.\.venv\Scripts\Activate.ps1
pytest
```

## Example articles and traces

Two real articles were generated by the complete pipeline and copied here without changing their stored content.

### Volcanoes

Topic: “How volcanoes work”.

- Markdown article: `examples/volcanoes-article.md`
- Sources: `examples/volcanoes-sources.json`
- Metadata and SEO: `examples/volcanoes-metadata.json`
- Review and fact-check record: `examples/volcanoes-review.json`

The successful run used three revision cycles, passed final verification, and is stored as Published.

### Dark Elves

Topic: “dark elves from warhammer universe”.

- Markdown article: `examples/dark-elves-article.md`
- Sources: `examples/dark-elves-sources.json`
- Metadata and SEO: `examples/dark-elves-metadata.json`
- Review and fact-check record: `examples/dark-elves-review.json`

The successful run used three revision cycles, passed final verification, and is stored as Rejected.

LangSmith traces for both articles: `examples/langsmith-trace.txt`

## Retrospective

All six agents were implemented and ran end to end. The Volcanoes article is the primary publishable example: it passed automated verification and was approved in human review. The Dark Elves article also passed automated verification, but it was rejected during human review because of leftover citation artifacts.

The observed Volcanoes run took 496 seconds and the Dark Elves run took 745 seconds. Local model loading, sequential agent calls, and revision cycles make generation slow. DDGS search was unreliable at first; topic-first queries, retries, and a 24-hour cache improved later runs. Fact-checking became more practical after section-based revision and verification caching. The final length rule accepts a body within 15% of the selected target.

Research downloads were restricted to public HTTPS pages, with DNS, SSRF, attachment, and content-type checks. Saved articles still require human approval or rejection. The current automated suite passed 122 tests with mocked external services.

Remaining limitations include occasional malformed or non-clickable citation markers, dependence on reachable public pages, and fact-checking that can only compare claims with the collected source text. Automated verification does not guarantee that every generated statement is correct. A longer retrospective is in `examples/RETROSPECTIVE.md`.

## Known limitations

- Local models can produce imperfect structured output; the application retries with JSON parsing, but a run can still fail.
- Web research depends on publicly reachable pages. Paywalled, blocked, or script-heavy sites are skipped.
- Fact-checking is limited to the collected sources. It cannot prove facts that those sources do not contain.
- Generation is sequential and can take a long time on local hardware, especially when larger models are loaded and unloaded.
- Combined citation markers such as `[S2, S4]` and occasional malformed markers may remain in saved Markdown and are not always converted into clickable links.
- The application stores articles only on the local filesystem.
- Prompt instructions reduce prompt-injection risk, but they cannot completely prevent a model from following instructions hidden in webpage text. Research content is isolated as untrusted data, structured outputs are validated, and research models are not given shell, filesystem, credential, or unrestricted network tools.
- Research downloads accept HTTPS pages only. HTTP URLs, private addresses, attachments, and unexpected content types are rejected.
