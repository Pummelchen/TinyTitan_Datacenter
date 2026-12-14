"""HTTPS-only Hugging Face metadata and inclusive byte-range transfers."""

import json
import subprocess
from urllib.parse import urlsplit


def download(url: str, *, timeout: int, span: tuple[int, int] | None = None) -> bytes:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username is not None:
        raise ValueError("model downloads require an HTTPS URL without embedded credentials")
    command = [
        "curl",
        "--disable",
        "--fail",
        "--silent",
        "--location",
        "--globoff",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--retry",
        "4",
        "--retry-all-errors",
        "--max-time",
        str(timeout),
    ]
    if span is not None:
        start, end = span
        if start < 0 or end < start:
            raise ValueError("invalid byte range")
        command.extend(["--range", f"{start}-{end}", "--max-filesize", str(end - start + 1)])
    result = subprocess.run([*command, "--", url], capture_output=True, check=True, timeout=timeout)
    if span is not None and len(result.stdout) != end - start + 1:
        raise ValueError("unexpected model range length")
    return result.stdout


def metadata(url: str, timeout: int) -> dict:
    return json.loads(download(url, timeout=timeout))
