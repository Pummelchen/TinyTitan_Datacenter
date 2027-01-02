#!/usr/bin/env python3
"""DHT-25 — secrets/PII scanner for training-data shards.

Every shard passes this scanner BEFORE tokenization (wiki Draft-Head-Training.md §7,
adversarial audit §19-A). Matches are scrubbed or the shard is excluded — never
trained on raw.

Usage:
    python3 tools/scan_secrets.py <path>... [--json out.json] [--fail-on-findings]

Exit codes: 0 = clean, 1 = findings (with --fail-on-findings), 2 = usage error.

Pattern classes:
  - API keys / tokens (GitHub PAT, OpenAI/Anthropic/DeepSeek-style keys, generic
    high-entropy assignments)
  - Private infrastructure (Tailscale 100.x IPs, internal hostnames, ssh URLs)
  - Credentials in URLs (user:pass@host)
  - PEM private key blocks
  - Email addresses (PII)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------- patterns

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("github_pat", re.compile(r"github_pat_[A-Za-z0-9_]{20,}")),
    ("ghp_token", re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}")),
    ("openai_key", re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}")),
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}")),
    ("generic_api_key", re.compile(r"(?i)(api[_-]?key|apikey|secret|token|passwd|password)\s*[:=]\s*['\"]?[A-Za-z0-9+/_-]{16,}")),
    ("aws_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("private_key_block", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("cred_in_url", re.compile(r"[a-z][a-z0-9+.-]*://[^/\s:@]+:[^/\s@]+@")),
    ("tailscale_ip", re.compile(r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}\b")),
    ("internal_ssh", re.compile(r"ssh://[^\s@]+@[A-Za-z0-9.-]+(?::\d+)?")),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("ipv4_private", re.compile(r"\b(?:10|172\.(?:1[6-9]|2\d|3[01])|192\.168)\.\d{1,3}\.\d{1,3}\b")),
]

# Allowlist: findings that are documentation-of-a-sweep or explicitly public
# identifiers may be suppressed per-line via inline comment `dht25-allow:<class>`.
ALLOW_MARKER = "dht25-allow:"

ENTROPY_ASSIGNMENT = re.compile(
    r"(?i)(key|secret|token|password|passwd|credential)s?\s*[:=]\s*['\"]?([A-Za-z0-9+/_=-]{20,})['\"]?"
)


def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


@dataclass
class Finding:
    path: str
    line: int
    klass: str
    excerpt: str  # redacted
    entropy: float | None = None


@dataclass
class ScanResult:
    findings: list[Finding] = field(default_factory=list)
    files_scanned: int = 0
    bytes_scanned: int = 0

    def to_json(self) -> dict:
        return {
            "files_scanned": self.files_scanned,
            "bytes_scanned": self.bytes_scanned,
            "findings": [
                {
                    "path": f.path,
                    "line": f.line,
                    "class": f.klass,
                    "excerpt": f.excerpt,
                    "entropy": f.entropy,
                }
                for f in self.findings
            ],
        }


def _redact(text: str, klass: str) -> str:
    """Redact the sensitive portion of an excerpt."""
    if klass in ("email",):
        return re.sub(r"[A-Za-z0-9._%+-]+@", "<redacted>@", text)
    if klass in ("tailscale_ip", "ipv4_private"):
        return re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", "<redacted-ip>", text)
    # generic: redact anything that looks like a key/token value
    return re.sub(r"[A-Za-z0-9+/_=-]{12,}", "<redacted>", text)


def scan_text(path: str, text: str, result: ScanResult) -> None:
    for lineno, line in enumerate(text.splitlines(), start=1):
        if ALLOW_MARKER in line:
            # line-level suppression; still record nothing
            continue
        for klass, pat in PATTERNS:
            for m in pat.finditer(line):
                excerpt = _redact(line.strip()[:160], klass)
                result.findings.append(
                    Finding(path=path, line=lineno, klass=klass, excerpt=excerpt)
                )
        # high-entropy assignment heuristic
        for m in ENTROPY_ASSIGNMENT.finditer(line):
            value = m.group(2)
            ent = shannon_entropy(value)
            if ent >= 4.0 and len(value) >= 20:
                result.findings.append(
                    Finding(
                        path=path,
                        line=lineno,
                        klass="high_entropy_assignment",
                        excerpt=_redact(line.strip()[:160], "high_entropy_assignment"),
                        entropy=round(ent, 2),
                    )
                )


def scan_path(path: Path, result: ScanResult) -> None:
    if path.is_dir():
        for child in sorted(path.rglob("*")):
            if child.is_file():
                scan_path(child, result)
        return
    try:
        data = path.read_bytes()
    except OSError:
        return
    # skip binary files
    if b"\x00" in data[:4096]:
        return
    result.files_scanned += 1
    result.bytes_scanned += len(data)
    try:
        text = data.decode("utf-8", errors="replace")
    except Exception:
        return
    scan_text(str(path), text, result)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", help="files or directories to scan")
    ap.add_argument("--json", dest="json_out", help="write JSON report here")
    ap.add_argument("--fail-on-findings", action="store_true")
    args = ap.parse_args(argv)

    result = ScanResult()
    for p in args.paths:
        scan_path(Path(p), result)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result.to_json(), indent=2))

    for f in result.findings:
        ent = f" entropy={f.entropy}" if f.entropy is not None else ""
        print(f"{f.path}:{f.line}: [{f.klass}]{ent} {f.excerpt}")
    print(
        f"scanned {result.files_scanned} files, {result.bytes_scanned} bytes, "
        f"{len(result.findings)} findings"
    )
    if args.fail_on_findings and result.findings:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
