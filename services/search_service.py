"""Web search helpers with HTTPS-only URL validation and DNS checks."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import socket
import time
from contextlib import contextmanager
from typing import Any, Callable, Iterator
from urllib.parse import urlparse, urlunparse

from ddgs import DDGS

from config import (
    BASE_DIR,
    MAX_SEARCH_QUERIES,
    MAX_SEARCH_RESULTS,
    MIN_VALID_SOURCES,
    REQUEST_TIMEOUT,
)
from exceptions import GenerationCancelledError, SearchError
from models.schemas import SearchHit

LogCallback = Callable[[str], None]
CancelCallback = Callable[[], bool]
SEARCH_CACHE_DIR = BASE_DIR / ".cache" / "search"
SEARCH_CACHE_TTL_SECONDS = 24 * 60 * 60
SEARCH_RETRY_DELAYS = (2, 5)
SEARCH_MAX_ATTEMPTS = 3
MAX_QUERY_WORDS = 12
MAX_QUERY_CHARS = 120
STOPWORDS = {
    "a",
    "an",
    "the",
    "and",
    "or",
    "of",
    "in",
    "on",
    "for",
    "to",
    "from",
    "with",
    "by",
    "as",
    "at",
    "is",
    "are",
    "was",
    "were",
    "be",
    "this",
    "that",
    "these",
    "those",
    "into",
    "about",
    "over",
    "after",
    "before",
    "between",
    "through",
    "during",
    "without",
    "within",
    "their",
    "them",
    "they",
    "its",
    "how",
    "what",
    "why",
    "when",
    "where",
    "who",
    "whom",
    "which",
    "does",
    "do",
    "did",
    "can",
    "could",
    "should",
    "would",
    "will",
}
STEM_SUFFIXES = (
    "ization",
    "isation",
    "ational",
    "fulness",
    "ousness",
    "iveness",
    "ation",
    "ition",
    "ement",
    "ness",
    "ment",
    "able",
    "ible",
    "tion",
    "sion",
    "ical",
    "ious",
    "eous",
    "ally",
    "ism",
    "ing",
    "edly",
    "ies",
    "ied",
    "ily",
    "ely",
    "ous",
    "ive",
    "ize",
    "ise",
    "est",
    "ers",
    "er",
    "ed",
    "es",
    "ly",
    "al",
    "ic",
    "s",
)

BLOCKED_HOSTS = {
    "localhost",
    "localhost.localdomain",
    "127.0.0.1",
    "0.0.0.0",
    "::1",
    "metadata.google.internal",
}
PROXY_ENV_VARS = (
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
    "no_proxy",
    "DDGS_PROXY",
)
BLOCKED_EXTENSIONS = (
    ".pdf",
    ".zip",
    ".rar",
    ".7z",
    ".exe",
    ".dll",
    ".msi",
    ".bat",
    ".cmd",
    ".ps1",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".ico",
    ".mp3",
    ".mp4",
    ".avi",
    ".mov",
    ".doc",
    ".docx",
    ".ppt",
    ".pptx",
    ".xls",
    ".xlsx",
)


def normalize_url(url: str) -> str:
    parsed = urlparse((url or "").strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path or "/"
    if path != "/" and path.endswith("/"):
        path = path[:-1]
    return urlunparse((scheme, netloc, path, "", parsed.query, ""))


def normalize_ip(ip_text: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    cleaned = (ip_text or "").split("%", 1)[0]
    ip = ipaddress.ip_address(cleaned)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def is_public_ip(ip_text: str) -> bool:
    """Return True only for globally routable public addresses."""
    try:
        ip = normalize_ip(ip_text)
    except ValueError:
        return False
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        return False
    return bool(ip.is_global)


def resolve_public_addresses(hostname: str) -> list[str]:
    """Resolve a hostname and return public IPs only if every address is public."""
    try:
        literal = normalize_ip(hostname)
        return [str(literal)] if is_public_ip(str(literal)) else []
    except ValueError:
        pass
    try:
        results = socket.getaddrinfo(hostname, None, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return []
    addresses: list[str] = []
    for result in results:
        ip_text = result[4][0]
        if not is_public_ip(ip_text):
            return []
        normalized = str(normalize_ip(ip_text))
        if normalized not in addresses:
            addresses.append(normalized)
    return addresses


def url_looks_like_attachment(url: str) -> bool:
    path = urlparse(url).path.lower()
    return any(path.endswith(ext) for ext in BLOCKED_EXTENSIONS)


def is_safe_public_url(url: str, resolve_dns: bool = True) -> bool:
    """Allow only public HTTPS URLs. Block local, private, and attachment targets."""
    try:
        parsed = urlparse((url or "").strip())
    except ValueError:
        return False
    if parsed.scheme != "https":
        return False
    if parsed.username or parsed.password:
        return False
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname or hostname in BLOCKED_HOSTS:
        return False
    if hostname.endswith(".localhost") or hostname.endswith(".local"):
        return False
    if url_looks_like_attachment(url):
        return False
    try:
        normalize_ip(hostname)
        return is_public_ip(hostname)
    except ValueError:
        pass
    if resolve_dns:
        return bool(resolve_public_addresses(hostname))
    return True


def deduplicate_hits(hits: list[SearchHit]) -> list[SearchHit]:
    seen: set[str] = set()
    unique: list[SearchHit] = []
    for hit in hits:
        key = normalize_url(hit.url)
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(hit)
    return unique


LOW_VALUE_HOSTS = (
    "youtube.com",
    "youtu.be",
    "vimeo.com",
    "reddit.com",
    "facebook.com",
    "instagram.com",
    "tiktok.com",
    "twitter.com",
    "x.com",
)
SHOP_PATH_MARKERS = (
    "/shop/",
    "/cart",
    "/checkout",
    "/product/",
    "/products/",
    "/store/",
)


def hostname_matches(hostname: str, domain: str) -> bool:
    host = (hostname or "").lower()
    return host == domain or host.endswith("." + domain)


def low_value_source_reason(url: str) -> str:
    """Return a rejection reason for sources that rarely yield readable articles."""
    parsed = urlparse(url)
    hostname = (parsed.hostname or "").lower()
    path = (parsed.path or "").lower()
    if any(hostname_matches(hostname, domain) for domain in LOW_VALUE_HOSTS):
        return "video or social media pages are not used as research sources"
    if any(marker in path for marker in SHOP_PATH_MARKERS):
        return "product listings are not used as research sources"
    return ""


def reliability_score(url: str) -> int:
    hostname = (urlparse(url).hostname or "").lower()
    path = (urlparse(url).path or "").lower()
    score = 0
    if hostname.endswith(".gov") or hostname.endswith(".edu"):
        score += 5
    if hostname.endswith(".gov.uk") or hostname.endswith(".ac.uk"):
        score += 5
    trusted_fragments = (
        "who.int",
        "nih.gov",
        "nasa.gov",
        "europa.eu",
        "oecd.org",
        "un.org",
        "nature.com",
        "science.org",
        "bbc.com",
        "reuters.com",
        "apnews.com",
        "britannica.com",
        "docs.",
        "developer.",
        "learn.",
    )
    if any(fragment in hostname for fragment in trusted_fragments):
        score += 3
    if "wikipedia.org" in hostname:
        score += 4
    if "/wiki/" in path or hostname_matches(hostname, "fandom.com") or hostname_matches(
        hostname, "miraheze.org"
    ):
        score += 5
    if low_value_source_reason(url):
        score -= 10
    return score


@contextmanager
def disable_environment_proxies() -> Iterator[None]:
    """Ignore untrusted proxy environment variables during research requests."""
    saved = {key: os.environ.pop(key) for key in PROXY_ENV_VARS if key in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


def concise_search_query(query: str) -> str:
    """Collapse a search query into a short, plain-text phrase."""
    text = " ".join((query or "").replace('"', " ").replace("'", " ").split())
    words = text.split()
    if len(words) > MAX_QUERY_WORDS:
        text = " ".join(words[:MAX_QUERY_WORDS])
    if len(text) > MAX_QUERY_CHARS:
        text = text[:MAX_QUERY_CHARS].rsplit(" ", 1)[0]
    return text.strip()


def significant_terms(text: str) -> list[str]:
    """Return distinctive lowercase terms used for query fallback and relevance checks."""
    terms: list[str] = []
    for token in re.findall(r"[A-Za-z0-9]+", (text or "").lower()):
        if token in STOPWORDS or len(token) < 3:
            continue
        if token not in terms:
            terms.append(token)
    return terms


def stem_term(term: str) -> str:
    """Reduce a token to a comparable stem for singular, plural, and derived forms."""
    word = (term or "").lower()
    changed = True
    while changed and len(word) >= 5:
        changed = False
        for suffix in STEM_SUFFIXES:
            if word.endswith(suffix) and len(word) - len(suffix) >= 4:
                word = word[: -len(suffix)]
                changed = True
                break
    return word


def terms_related(left: str, right: str) -> bool:
    """Return True when two tokens are the same word or a related form."""
    first = stem_term(left)
    second = stem_term(right)
    if not first or not second:
        return False
    if first == second:
        return True
    shorter, longer = (first, second) if len(first) <= len(second) else (second, first)
    return len(shorter) >= 5 and longer.startswith(shorter)


def topic_terms(topic: str, query: str = "") -> list[str]:
    """Combine topic and query terms so misspellings do not hide planned keywords."""
    terms = significant_terms(topic)
    for term in significant_terms(query):
        if term not in terms:
            terms.append(term)
    return terms


def matching_topic_terms(hit: SearchHit, terms: list[str]) -> list[str]:
    """Return topic terms that match related forms in the title, snippet, or URL."""
    haystack_tokens = significant_terms(f"{hit.title} {hit.snippet} {hit.url}")
    matched: list[str] = []
    for term in terms:
        if any(terms_related(term, token) for token in haystack_tokens):
            matched.append(term)
    return matched


def relevance_score(hit: SearchHit, terms: list[str]) -> int:
    return len(matching_topic_terms(hit, terms))


def fallback_search_queries(topic: str) -> list[str]:
    """Build simpler topic queries used only when planned searches are insufficient."""
    queries: list[str] = []
    concise = concise_search_query(topic)
    if concise:
        queries.append(concise)
    terms = significant_terms(topic)
    if terms:
        shortened = " ".join(terms[:6])
        if shortened and shortened not in queries:
            queries.append(shortened)
    return queries[:MAX_SEARCH_QUERIES]


def relevance_rejection_reason(hit: SearchHit, topic: str, query: str = "") -> str:
    """Keyword overlap is used for ranking. Missing exact overlap is not a rejection."""
    _ = (hit, topic, query)
    return ""


def _emit(log: LogCallback | None, message: str) -> None:
    if log:
        log(message)


def _check_cancel(should_cancel: CancelCallback | None) -> None:
    if should_cancel and should_cancel():
        raise GenerationCancelledError()


def wait_with_cancel(seconds: float, should_cancel: CancelCallback | None = None) -> None:
    """Sleep in short intervals so cancellation still works during retry delays."""
    deadline = time.monotonic() + max(0.0, seconds)
    while True:
        _check_cancel(should_cancel)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        time.sleep(min(0.2, remaining))


def _cache_path(query: str):
    digest = hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()
    return SEARCH_CACHE_DIR / f"{digest}.json"


def load_cached_search_results(query: str) -> list[dict[str, Any]] | None:
    """Return unexpired successful cached results, or None on miss."""
    path = _cache_path(query)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    cached_at = float(payload.get("cached_at") or 0)
    results = payload.get("results") or []
    if not results or time.time() - cached_at > SEARCH_CACHE_TTL_SECONDS:
        return None
    cleaned: list[dict[str, Any]] = []
    for item in results:
        if isinstance(item, dict) and (item.get("href") or item.get("url")):
            cleaned.append(item)
    return cleaned or None


def save_cached_search_results(query: str, results: list[dict[str, Any]]) -> None:
    """Cache successful non-empty search results only."""
    if not results:
        return
    SEARCH_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "query": query,
        "cached_at": time.time(),
        "results": results,
    }
    path = _cache_path(query)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=True), encoding="utf-8")
    tmp_path.replace(path)


def search_web(
    queries: list[str],
    max_results: int = MAX_SEARCH_RESULTS,
    topic: str = "",
    log: LogCallback | None = None,
    should_cancel: CancelCallback | None = None,
) -> list[SearchHit]:
    """Search the web and return unique public HTTPS results."""
    planned: list[str] = []
    planned_keys: set[str] = set()
    for query in queries[:MAX_SEARCH_QUERIES]:
        cleaned = concise_search_query(query)
        key = cleaned.lower()
        if cleaned and key not in planned_keys:
            planned.append(cleaned)
            planned_keys.add(key)

    collected: list[SearchHit] = []
    seen: set[str] = set()
    executed: list[str] = []
    raw_count = 0
    rejected_count = 0
    duplicate_count = 0
    raw_found = False
    extracted_terms = topic_terms(topic)
    if extracted_terms:
        _emit(log, f"Extracted topic terms: {', '.join(extracted_terms)}")

    def overlapping_count() -> int:
        terms = topic_terms(topic)
        return sum(1 for hit in collected if relevance_score(hit, terms) > 0)

    def consider(item: dict[str, Any], query: str) -> None:
        nonlocal raw_count, rejected_count, duplicate_count, raw_found
        raw_count += 1
        raw_found = True
        url = item.get("href") or item.get("url") or ""
        title = item.get("title") or url
        snippet = item.get("body") or item.get("snippet") or ""
        key = normalize_url(url)
        if not key:
            rejected_count += 1
            _emit(log, "Rejected search result: missing URL.")
            return
        if key in seen:
            duplicate_count += 1
            _emit(log, f"Rejected search result {url}: duplicate URL.")
            return
        if not is_safe_public_url(url, resolve_dns=True):
            rejected_count += 1
            seen.add(key)
            _emit(
                log,
                (
                    f"Rejected search result {url}: source validation failed "
                    "(HTTPS, DNS, SSRF, or attachment rules)."
                ),
            )
            return
        low_value_reason = low_value_source_reason(url)
        if low_value_reason:
            rejected_count += 1
            seen.add(key)
            _emit(log, f"Rejected search result {url}: {low_value_reason}.")
            return
        hit = SearchHit(title=title, url=url, snippet=snippet)
        terms = topic_terms(topic or query, query)
        matched = matching_topic_terms(hit, terms)
        seen.add(key)
        collected.append(hit)
        if matched:
            _emit(
                log,
                f"Candidate {url} matching terms: {', '.join(matched)}",
            )
        else:
            _emit(
                log,
                f"Candidate {url} matching terms: none. Kept for ranking and content validation.",
            )

    def run_queries(client: DDGS, query_list: list[str], label: str) -> None:
        per_query = max(1, max_results // max(len(query_list), 1) + 2)
        for query in query_list:
            _check_cancel(should_cancel)
            executed.append(query)
            cached = load_cached_search_results(query)
            if cached:
                _emit(log, f"Search cache hit: {query}")
                _emit(log, f"Search query returned {len(cached)} cached result(s): {query}")
                for item in cached:
                    consider(item, query)
                continue
            raw_results: list[dict[str, Any]] = []
            for attempt in range(1, SEARCH_MAX_ATTEMPTS + 1):
                _check_cancel(should_cancel)
                if attempt > 1:
                    delay = SEARCH_RETRY_DELAYS[attempt - 2]
                    _emit(
                        log,
                        f"Retrying search query {query} (attempt {attempt}/{SEARCH_MAX_ATTEMPTS}) after {delay}s.",
                    )
                    wait_with_cancel(delay, should_cancel)
                _emit(log, f"Running {label} search query: {query}")
                try:
                    raw_results = client.text(query, max_results=per_query) or []
                except Exception as exc:
                    raw_results = []
                    message = str(exc) or type(exc).__name__
                    if "no results found" in message.lower():
                        _emit(log, f"Search query returned no results: {query}")
                    else:
                        _emit(log, f"Search query failed: {query}: {message}")
                    continue
                if not raw_results:
                    _emit(log, f"Search query returned no results: {query}")
                    continue
                _emit(log, f"Search query returned {len(raw_results)} raw result(s): {query}")
                save_cached_search_results(query, raw_results)
                break
            for item in raw_results:
                consider(item, query)

    try:
        with disable_environment_proxies():
            with DDGS(timeout=REQUEST_TIMEOUT, proxy=None, verify=True) as client:
                run_queries(client, planned, "planned")
                remaining_queries = max(0, MAX_SEARCH_QUERIES - len(executed))
                if overlapping_count() < MIN_VALID_SOURCES and remaining_queries:
                    executed_keys = {item.lower() for item in executed}
                    fallbacks = [
                        query
                        for query in fallback_search_queries(
                            topic or (planned[0] if planned else "")
                        )
                        if query.lower() not in executed_keys
                    ][:remaining_queries]
                    if fallbacks:
                        _emit(log, "Using simpler fallback search queries.")
                        run_queries(client, fallbacks, "fallback")
    except (SearchError, GenerationCancelledError):
        raise
    except Exception as exc:
        if not collected:
            raise SearchError(f"Web search failed: {exc}") from exc
        _emit(log, f"Search client error after partial results: {exc}")

    rank_terms = topic_terms(topic)
    collected.sort(
        key=lambda hit: (relevance_score(hit, rank_terms), reliability_score(hit.url)),
        reverse=True,
    )
    selected = collected[: min(max_results, MAX_SEARCH_RESULTS)]
    accepted_count = len(selected)
    _emit(
        log,
        (
            f"Search summary: raw={raw_count} accepted={accepted_count} "
            f"rejected={rejected_count} duplicates={duplicate_count}."
        ),
    )

    if not selected:
        if raw_found:
            raise SearchError(
                "Web search failed: no usable results remained after source "
                "validation and relevance checks."
            )
        raise SearchError("Web search failed: No results found.")

    return selected
