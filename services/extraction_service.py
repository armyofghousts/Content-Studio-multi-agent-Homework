"""Download public HTTPS pages and extract readable article text."""

from __future__ import annotations

import http.client
import json
import socket
import ssl
from typing import Any
from urllib.parse import parse_qs, unquote, urlencode, urljoin, urlparse

from bs4 import BeautifulSoup

from config import HTTP_RETRY_COUNT, MAX_RESPONSE_BYTES, MIN_SOURCE_CHARS, REQUEST_TIMEOUT
from services.search_service import (
    disable_environment_proxies,
    is_public_ip,
    is_safe_public_url,
    low_value_source_reason,
    resolve_public_addresses,
    url_looks_like_attachment,
)

ALLOWED_CONTENT_TYPES = ("text/html", "text/plain")
ALLOWED_API_CONTENT_TYPES = ("application/json", "text/json")
TRANSIENT_STATUS = {408, 425, 429, 500, 502, 503, 504}
REDIRECT_STATUS = {301, 302, 303, 307, 308}
USER_AGENT = "AIBlogGenerator/1.0 (educational research; local article generator)"
HTML_ACCEPT = "text/html,text/plain;q=0.9"
JSON_ACCEPT = "application/json"
MEDIAWIKI_API_PATHS = ("/w/api.php", "/api.php", "/mediawiki/api.php")
_MEDIAWIKI_API_CACHE: dict[str, str] = {}
BINARY_SIGNATURES = (
    b"%PDF",
    b"PK\x03\x04",
    b"PK\x05\x06",
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
    b"GIF87a",
    b"GIF89a",
    b"MZ",
    b"\x7fELF",
    b"Rar!\x1a\x07",
    b"7z\xbc\xaf'\x1c",
)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """Connect to a previously validated IP while verifying the TLS hostname."""

    def __init__(
        self,
        host: str,
        port: int,
        pinned_ip: str,
        timeout: float,
        context: ssl.SSLContext,
    ) -> None:
        super().__init__(host, port=port, timeout=timeout, context=context)
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        sock = socket.create_connection((self._pinned_ip, self.port), self.timeout)
        try:
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
        except Exception:
            sock.close()
            raise


def ssl_context() -> ssl.SSLContext:
    context = ssl.create_default_context()
    context.check_hostname = True
    context.verify_mode = ssl.CERT_REQUIRED
    return context


def _normalized_content_type(content_type: str) -> str:
    return (content_type or "").split(";")[0].strip().lower()


def _content_type_allowed(content_type: str) -> bool:
    return _normalized_content_type(content_type) in ALLOWED_CONTENT_TYPES


def _api_content_type_allowed(content_type: str) -> bool:
    return _normalized_content_type(content_type) in ALLOWED_API_CONTENT_TYPES


def _is_attachment_disposition(content_disposition: str) -> bool:
    lowered = (content_disposition or "").lower()
    return "attachment" in lowered


def _looks_binary(payload: bytes) -> bool:
    sample = payload[:16]
    if any(sample.startswith(signature) for signature in BINARY_SIGNATURES):
        return True
    if sample.startswith(b"RIFF") and b"WEBP" in payload[:16]:
        return True
    if b"\x00" in payload[:1024]:
        return True
    return False


def validate_research_url(url: str) -> bool:
    """Validate scheme, host, DNS result, and attachment path before connecting."""
    if url_looks_like_attachment(url):
        return False
    return is_safe_public_url(url, resolve_dns=True)


def request_target(url: str) -> tuple[str, str, int, str]:
    """Return hostname, pinned-ready path, port, and Host header for a URL."""
    parsed = urlparse(url)
    hostname = parsed.hostname or ""
    port = parsed.port or 443
    path = parsed.path or "/"
    if parsed.query:
        path += "?" + parsed.query
    host_header = hostname if port == 443 else f"{hostname}:{port}"
    return hostname, path, port, host_header


def https_request(url: str, accept: str = HTML_ACCEPT) -> dict[str, Any]:
    """Fetch one HTTPS URL through a pinned public IP with TLS verification."""
    hostname, path, port, host_header = request_target(url)
    addresses = resolve_public_addresses(hostname)
    if not addresses or not all(is_public_ip(ip) for ip in addresses):
        raise ValueError("DNS resolution failed or returned a non-public address.")
    pinned_ip = addresses[0]
    if not is_public_ip(pinned_ip):
        raise ValueError("Refusing to connect to a non-public address.")
    headers = {
        "Host": host_header,
        "User-Agent": USER_AGENT,
        "Accept": accept,
        "Connection": "close",
    }
    with disable_environment_proxies():
        connection = _PinnedHTTPSConnection(
            hostname, port, pinned_ip, REQUEST_TIMEOUT, ssl_context()
        )
        try:
            connection.request("GET", path, headers=headers)
            response = connection.getresponse()
            content_length = response.getheader("Content-Length")
            if content_length and content_length.isdigit() and int(content_length) > MAX_RESPONSE_BYTES:
                raise ValueError("Response exceeded the 5 MB size limit.")
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = response.read(16384)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_RESPONSE_BYTES:
                    raise ValueError("Response exceeded the 5 MB size limit.")
                chunks.append(chunk)
            body = b"".join(chunks)
            return {
                "status_code": response.status,
                "headers": {key.lower(): value for key, value in response.getheaders()},
                "body": body,
                "pinned_ip": pinned_ip,
                "url": url,
            }
        finally:
            connection.close()


def _download_failure_reason(exc: Exception) -> str:
    message = str(exc) or type(exc).__name__
    lowered = message.lower()
    if "5 mb" in lowered or "size limit" in lowered:
        return f"Webpage extraction failed: {message}"
    if "dns" in lowered or "non-public" in lowered:
        return f"Source validation failed: {message}"
    if isinstance(exc, ssl.SSLError):
        return f"Webpage extraction failed: TLS error ({message})"
    return f"Webpage extraction failed: {message}"


def download_public_page_detailed(url: str) -> tuple[dict[str, Any] | None, str]:
    """Download a public page and return (page, failure_reason)."""
    current_url = url
    for _redirect in range(5):
        if not validate_research_url(current_url):
            if url_looks_like_attachment(current_url):
                return None, (
                    f"Source validation failed: attachment URL rejected: {current_url}"
                )
            return None, (
                "Source validation failed: URL is not a public HTTPS target "
                f"or failed DNS/SSRF checks: {current_url}"
            )
        response: dict[str, Any] | None = None
        last_error: Exception | None = None
        for attempt in range(HTTP_RETRY_COUNT + 1):
            try:
                response = https_request(current_url)
                if response["status_code"] in TRANSIENT_STATUS and attempt < HTTP_RETRY_COUNT:
                    continue
                break
            except (TimeoutError, socket.timeout, socket.gaierror, OSError, ssl.SSLError, ValueError) as exc:
                last_error = exc
                if attempt >= HTTP_RETRY_COUNT:
                    return None, _download_failure_reason(exc)
        if response is None:
            if last_error:
                return None, _download_failure_reason(last_error)
            return None, f"Webpage extraction failed: no response from {current_url}"

        status = int(response["status_code"])
        headers = response["headers"]
        if status in REDIRECT_STATUS:
            location = headers.get("location")
            if not location:
                return None, f"Webpage extraction failed: redirect without Location from {current_url}"
            current_url = urljoin(current_url, location)
            continue
        if status >= 400:
            return None, f"Webpage extraction failed: HTTP {status} for {current_url}"

        content_type = headers.get("content-type", "")
        if not content_type or not _content_type_allowed(content_type):
            return None, (
                "Source validation failed: unsupported or missing content type "
                f"for {current_url}"
            )
        if _is_attachment_disposition(headers.get("content-disposition", "")):
            return None, f"Source validation failed: attachment download rejected: {current_url}"
        body = response["body"]
        if _looks_binary(body):
            return None, f"Source validation failed: binary content rejected: {current_url}"
        encoding = "utf-8"
        if "charset=" in content_type.lower():
            encoding = content_type.split("charset=", 1)[1].split(";")[0].strip() or "utf-8"
        text = body.decode(encoding, errors="replace")
        return {
            "url": current_url,
            "content_type": content_type.split(";")[0].strip().lower(),
            "text": text,
        }, ""
    return None, f"Webpage extraction failed: too many redirects for {url}"


def download_public_page(url: str) -> dict[str, Any] | None:
    """Download a public HTML or text page. Return None if the source should be skipped."""
    page, _reason = download_public_page_detailed(url)
    return page


def is_disambiguation_page(title: str, content: str) -> bool:
    """Return True for encyclopedia disambiguation pages with no article body."""
    if (title or "").lower().endswith("(disambiguation)"):
        return True
    head = " ".join((content or "").lower().split()[:50])
    return " may refer to:" in f" {head}" or " can mean:" in f" {head}"


def extract_readable_content(page_text: str, content_type: str) -> tuple[str, str]:
    """Return (title, extracted_text) from HTML or plain text. Scripts are not executed."""
    if content_type == "text/plain":
        cleaned = " ".join(page_text.split())
        return "", cleaned

    soup = BeautifulSoup(page_text, "lxml")
    for tag in soup(
        ["script", "style", "noscript", "iframe", "svg", "form", "nav", "footer", "aside"]
    ):
        tag.decompose()
    for selector in (
        "#toc",
        ".mw-editsection",
        ".navbox",
        ".noprint",
        ".mw-jump-link",
        ".reflist",
        ".reference",
    ):
        for node in soup.select(selector):
            node.decompose()

    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    heading = soup.find("h1")
    if heading and heading.get_text(strip=True):
        title = heading.get_text(" ", strip=True) or title

    container = (
        soup.select_one("#mw-content-text .mw-parser-output")
        or soup.select_one("#mw-content-text")
        or soup.find("article")
        or soup.find("main")
        or soup.find(attrs={"role": "main"})
    )
    if container is None:
        container = soup.body or soup

    paragraphs = [
        node.get_text(" ", strip=True)
        for node in container.find_all(["p", "h2", "h3", "li"])
        if node.get_text(strip=True)
    ]
    text = "\n".join(paragraphs).strip()
    if len(text) < MIN_SOURCE_CHARS:
        text = container.get_text("\n", strip=True)
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    return title, text


def mediawiki_article_title(url: str) -> str:
    """Extract a MediaWiki article title from a public wiki URL."""
    parsed = urlparse(url)
    path = unquote(parsed.path or "")
    if "/wiki/" in path:
        title = path.split("/wiki/", 1)[1].strip("/")
        if title and not title.lower().startswith("special:"):
            return title.replace("_", " ")
    query = parse_qs(parsed.query)
    if path.endswith("/index.php") and query.get("title"):
        title = query["title"][0].strip()
        if title and not title.lower().startswith("special:"):
            return title.replace("_", " ")
    return ""


def _download_json_detailed(url: str) -> tuple[dict[str, Any] | None, str]:
    """Download JSON through the dedicated MediaWiki API path."""
    current_url = url
    for _redirect in range(5):
        if not validate_research_url(current_url):
            return None, (
                "Source validation failed: MediaWiki API URL is not a public HTTPS "
                f"target or failed DNS/SSRF checks: {current_url}"
            )
        response: dict[str, Any] | None = None
        last_error: Exception | None = None
        for attempt in range(HTTP_RETRY_COUNT + 1):
            try:
                response = https_request(current_url, accept=JSON_ACCEPT)
                if response["status_code"] in TRANSIENT_STATUS and attempt < HTTP_RETRY_COUNT:
                    continue
                break
            except (TimeoutError, socket.timeout, socket.gaierror, OSError, ssl.SSLError, ValueError) as exc:
                last_error = exc
                if attempt >= HTTP_RETRY_COUNT:
                    return None, _download_failure_reason(exc)
        if response is None:
            if last_error:
                return None, _download_failure_reason(last_error)
            return None, f"Webpage extraction failed: no MediaWiki API response from {current_url}"

        status = int(response["status_code"])
        headers = response["headers"]
        if status in REDIRECT_STATUS:
            location = headers.get("location")
            if not location:
                return None, f"Webpage extraction failed: MediaWiki API redirect without Location from {current_url}"
            current_url = urljoin(current_url, location)
            continue
        if status >= 400:
            return None, f"Webpage extraction failed: MediaWiki API HTTP {status} for {current_url}"
        content_type = headers.get("content-type", "")
        if not _api_content_type_allowed(content_type):
            return None, (
                "Source validation failed: MediaWiki API returned a non-JSON content type "
                f"for {current_url}"
            )
        if _is_attachment_disposition(headers.get("content-disposition", "")):
            return None, f"Source validation failed: attachment download rejected: {current_url}"
        body = response["body"]
        if _looks_binary(body):
            return None, f"Source validation failed: binary content rejected: {current_url}"
        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None, f"Webpage extraction failed: MediaWiki API returned invalid JSON for {current_url}"
        if not isinstance(payload, dict):
            return None, f"Webpage extraction failed: MediaWiki API returned an unexpected payload for {current_url}"
        return payload, ""
    return None, f"Webpage extraction failed: too many MediaWiki API redirects for {url}"


def discover_mediawiki_api(url: str) -> str:
    """Find a public MediaWiki API endpoint on the same host as the article URL."""
    parsed = urlparse(url)
    host_key = f"{parsed.scheme}://{parsed.hostname}"
    cached = _MEDIAWIKI_API_CACHE.get(host_key)
    if cached:
        return cached
    for api_path in MEDIAWIKI_API_PATHS:
        api_url = f"{host_key}{api_path}"
        probe = api_url + "?" + urlencode(
            {"action": "query", "meta": "siteinfo", "siprop": "general", "format": "json"}
        )
        payload, _reason = _download_json_detailed(probe)
        if not payload:
            continue
        general = ((payload.get("query") or {}).get("general") or {})
        generator = str(general.get("generator") or "")
        if general.get("sitename") or generator.lower().startswith("mediawiki"):
            _MEDIAWIKI_API_CACHE[host_key] = api_url
            return api_url
    return ""


def _parse_html_from_mediawiki(payload: dict[str, Any]) -> tuple[str, str]:
    parse = payload.get("parse") or {}
    title = str(parse.get("title") or "")
    text = parse.get("text")
    if isinstance(text, dict):
        html = str(text.get("*") or "")
    else:
        html = str(text or "")
    return title, html


def fetch_mediawiki_extract(url: str) -> tuple[dict[str, str] | None, str]:
    """Retrieve article text from a public MediaWiki API on the same host."""
    title = mediawiki_article_title(url)
    if not title:
        return None, ""
    api_url = discover_mediawiki_api(url)
    if not api_url:
        return None, f"Webpage extraction failed: no public MediaWiki API was available for {url}"

    parse_url = api_url + "?" + urlencode(
        {
            "action": "parse",
            "page": title,
            "prop": "text",
            "format": "json",
            "formatversion": "2",
            "disableeditsection": "1",
            "redirects": "1",
        }
    )
    payload, reason = _download_json_detailed(parse_url)
    html = ""
    page_title = title
    if payload and not payload.get("error"):
        page_title, html = _parse_html_from_mediawiki(payload)
    if not html:
        extract_url = api_url + "?" + urlencode(
            {
                "action": "query",
                "prop": "extracts",
                "explaintext": "1",
                "redirects": "1",
                "titles": title,
                "format": "json",
            }
        )
        extract_payload, extract_reason = _download_json_detailed(extract_url)
        if not extract_payload:
            return None, reason or extract_reason
        pages = ((extract_payload.get("query") or {}).get("pages") or {})
        extract = ""
        for page in pages.values():
            if isinstance(page, dict) and page.get("extract"):
                page_title = str(page.get("title") or page_title)
                extract = str(page.get("extract") or "")
                break
        if not extract:
            return None, f"Webpage extraction failed: MediaWiki API returned no article text for {url}"
        if is_disambiguation_page(page_title, extract):
            return None, f"Webpage extraction failed: disambiguation page skipped: {url}"
        if len(extract) < MIN_SOURCE_CHARS:
            return None, (
                "Webpage extraction failed: extracted content was empty or too short "
                f"for {url}"
            )
        return {"url": url, "title": page_title, "content": extract}, ""

    extracted_title, content = extract_readable_content(html, "text/html")
    page_title = extracted_title or page_title or title
    if is_disambiguation_page(page_title, content):
        return None, f"Webpage extraction failed: disambiguation page skipped: {url}"
    if len(content) < MIN_SOURCE_CHARS:
        return None, (
            "Webpage extraction failed: extracted content was empty or too short "
            f"for {url}"
        )
    return {"url": url, "title": page_title, "content": content}, ""


def fetch_and_extract_detailed(url: str) -> tuple[dict[str, str] | None, str]:
    low_value_reason = low_value_source_reason(url)
    if low_value_reason:
        return None, f"Source selection skipped {url}: {low_value_reason}"

    if mediawiki_article_title(url):
        extracted, mediawiki_reason = fetch_mediawiki_extract(url)
        if extracted:
            return extracted, ""
        html_extracted, html_reason = _extract_from_html_page(url)
        if html_extracted:
            return html_extracted, ""
        combined = "; ".join(part for part in (mediawiki_reason, html_reason) if part)
        return None, combined or f"Webpage extraction failed: {url}"

    return _extract_from_html_page(url)


def _extract_from_html_page(url: str) -> tuple[dict[str, str] | None, str]:
    downloaded, reason = download_public_page_detailed(url)
    if not downloaded:
        return None, reason or f"Webpage extraction failed: {url}"
    title, content = extract_readable_content(
        downloaded["text"], downloaded["content_type"]
    )
    if is_disambiguation_page(title, content):
        return None, f"Webpage extraction failed: disambiguation page skipped: {downloaded['url']}"
    if len(content) < MIN_SOURCE_CHARS:
        return None, (
            "Webpage extraction failed: extracted content was empty or too short "
            f"for {downloaded['url']}"
        )
    return {
        "url": downloaded["url"],
        "title": title,
        "content": content,
    }, ""


def fetch_and_extract(url: str) -> dict[str, str] | None:
    extracted, _reason = fetch_and_extract_detailed(url)
    return extracted
