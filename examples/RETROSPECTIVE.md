# Retrospective

This retrospective is based on the implemented application, the automated test run, and one complete local generation of the topic “How the water cycle works”.

## What worked well

- The six-agent LangGraph workflow ran end to end: research, outline, writing, fact-checking, one revision cycle, editing, final verification, SEO, and local save.
- Real web research collected usable public sources, including a NASA page, and skipped inaccessible candidates.
- Structured Ollama output worked for query planning and later agent steps when reasoning was disabled.
- The Flask UI stayed usable during background generation, and the library showed only the verified article with Pending Approval status.
- LangSmith returned a real trace ID and URL for the successful run.
- Automated tests passed with mocked external services: 40 tests.

## What was difficult

- Local model loading and unloading made the full pipeline slow. The successful 500-word run took about 8.5 minutes.
- The first live run failed in the Editor with an Ollama “token repeat limit reached” error. Retries, a repeat penalty, and an editor fallback were added after that failure.
- Keeping citations useful without making the prose repetitive was hard for the local writer and editor models.

## Model limitations

- The Writer and Editor sometimes added decorative characters, such as emojis in the title, even though the article is meant to be a clean Markdown post.
- The Editor did not keep the finished article within about 10% of the 500-word target. The saved article counted 673 words, including citations and the Sources section.
- Fact-checking with a local model is cautious but not perfect. It can accept broadly related citations and may miss subtle overstatement.

## Research limitations

- Some search results could not be downloaded or extracted, so they were skipped.
- Only public HTML and plain-text pages were used. Paywalled or script-heavy pages were not available as evidence.
- The final article cited three of the accepted sources. Unused sources were omitted from the saved Sources section.

## Fact-checking limitations

- Verification is limited to the downloaded source text. It cannot confirm facts outside that evidence.
- The successful run needed one revision cycle before the article passed and later passed final verification after editing.
- Repeated inline citations made the draft easy to trace, but they also show that the models treated citation density as a safety strategy.

## Performance considerations

- Only one model request runs at a time, which protects memory but increases total runtime.
- Larger models such as `gemma3:12b` and `qwen3:14b` dominate the writing, editing, and fact-checking time.
- Source analysis is chunked to stay within the 8192-token context window, which adds extra model calls during research.

## Potential future improvements

- Stronger length control in the Writer and Editor.
- Cleaner citation style with fewer repeated markers in every sentence.
- Better source ranking toward official and primary pages.
- Optional caching of research results for the same topic.
- A small post-edit cleanup step that removes decorative characters without adding facts.
