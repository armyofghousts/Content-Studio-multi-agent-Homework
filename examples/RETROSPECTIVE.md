# Retrospective

This retrospective describes the final application, the current automated test suite, and the Volcanoes and Dark Elves generation runs.

## What worked well

- All six agents were implemented: Researcher, Outliner, Writer, Fact-checker, Editor, and SEO.
- The LangGraph workflow ran end to end, including fact-check revision loops, final verification, SEO, and local save.
- The Volcanoes run completed successfully, passed final verification, and was later approved as Published. It is the primary publishable example.
- The Dark Elves run also completed and passed automated verification. It was rejected during human review and remains an example of the approval gate, not the primary publishable article.
- LangSmith returned real trace IDs and URLs for both successful runs.
- The current automated suite passed 122 tests with mocked Ollama, search, and LangSmith.

## Generation time

The observed Volcanoes run took 496 seconds. The observed Dark Elves run took 745 seconds. Those times are about 8 to 12 minutes on the local hardware used for these runs. Sequential model loading and unloading, fact-checking, and revision cycles account for most of the duration.

## Research reliability

DDGS search was unreliable in earlier runs. Queries could fail, return no results, or ignore the original topic. The Researcher now uses the original topic as the first query, runs at most three distinct queries, retries failed or empty searches, and stores successful query results in a local cache for 24 hours.

Search snippets are not used as evidence. Each candidate source must be downloaded and extracted, then checked for relevance and reliability. Pages that cannot be extracted are skipped.

## Research security

Research downloads accept public HTTPS pages only. HTTP URLs, private or local addresses, attachments, and unexpected content types are rejected. DNS and SSRF checks run before a page is fetched. Webpage text is treated as untrusted data. These controls reduce risk; they do not make research risk-free.

## Fact-checking and revisions

Early fact-checking was slow and often rechecked unchanged text. The Fact-checker now revises only the affected sections and reuses cached verification results for unchanged sections. If verification fails and revisions remain, the Writer rewrites the flagged sections and the Fact-checker runs again. After editing, the same Fact-checker performs final verification.

Fact-checking is limited to the downloaded source text. A passed automated review does not guarantee that every statement in the article is correct.

## Length control

The Writer and Editor aim at the selected word count. The finished article body is accepted within 15% of that target. Title, citation markers, citation URLs, and the Sources section are excluded from the body count.

## Human approval

Every saved article starts as Pending Approval. A person can approve, reject, download, or delete it. Approval updates local status only. Nothing is published to an external site. The Volcanoes article was approved. The Dark Elves article was rejected.

## Remaining limitations

- Local models can still produce imperfect structured output or awkward prose.
- Combined markers such as `[S2, S4]` and occasional malformed markers such as `Ⓢ2` may remain in saved Markdown. Some citations are therefore not clickable.
- The browser hides ordinary inline citation markers, but downloaded Markdown keeps the stored citations unchanged.
- Web research still depends on publicly reachable pages.
- Generation remains sequential and can take several minutes per article.
- Human review is still needed before an article is treated as publishable.
