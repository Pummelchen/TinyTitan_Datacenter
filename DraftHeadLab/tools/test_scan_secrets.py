#!/usr/bin/env python3
"""Tests for tools/scan_secrets.py (DHT-25). Run: python3 tools/test_scan_secrets.py"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import scan_secrets as sc  # noqa: E402


def check(name: str, cond: bool) -> None:
    status = "PASS" if cond else "FAIL"
    print(f"{status}: {name}")
    if not cond:
        sys.exit(1)


def main() -> None:
    # 1. clean text produces no findings
    r = sc.ScanResult()
    sc.scan_text("clean.txt", "hello world\nthis is a normal line\n", r)
    check("clean text -> 0 findings", len(r.findings) == 0)

    # 2. GitHub PAT detected
    r = sc.ScanResult()
    # clearly synthetic token (NOT a real credential) that still matches the
    # github_pat_ pattern; constructed from parts so push protection does not
    # flag a realistic-looking literal
    fake_pat = "github_pat_" + "SYNTHETIC" + "TESTTOKEN" + "0000000000000000000000000000000000000000000000000000000000000"
    sc.scan_text("t.txt", f"token = {fake_pat}\n", r)
    check("github_pat detected", any(f.klass == "github_pat" for f in r.findings))

    # 3. Tailscale IP detected
    r = sc.ScanResult()
    # synthetic Tailscale-range IP (100.64.0.0/10 CGNAT range, not a real address)
    sc.scan_text("t.txt", "serve on http://100.64.0.1:8089/v1\n", r)
    check("tailscale_ip detected", any(f.klass == "tailscale_ip" for f in r.findings))

    # 4. Email detected and redacted
    r = sc.ScanResult()
    sc.scan_text("t.txt", "contact andre.borchert@example.com for details\n", r)
    check("email detected", any(f.klass == "email" for f in r.findings))
    check("email redacted in excerpt", all("andre.borchert@" not in f.excerpt for f in r.findings))

    # 5. Private key block detected
    r = sc.ScanResult()
    sc.scan_text("t.txt", "-----BEGIN OPENSSH PRIVATE KEY-----\nabc\n", r)
    check("private key block detected", any(f.klass == "private_key_block" for f in r.findings))

    # 6. High-entropy assignment detected
    r = sc.ScanResult()
    sc.scan_text("t.txt", "api_key = 'xK9mQ2vL7pR4wN8zT3yB6cD1fH5jG0a'\n", r)
    check("high-entropy assignment detected",
          any(f.klass in ("generic_api_key", "high_entropy_assignment") for f in r.findings))

    # 7. Allow marker suppresses a line
    r = sc.ScanResult()
    sc.scan_text("t.txt", "see 100.64.0.1 dht25-allow:tailscale_ip\n", r)
    check("allow marker suppresses line", len(r.findings) == 0)

    # 8. Cred-in-URL detected
    r = sc.ScanResult()
    sc.scan_text("t.txt", "ssh://user:SYNTHETICpassword@host.example.local:2222/repo\n", r)
    check("cred_in_url detected", any(f.klass == "cred_in_url" for f in r.findings))

    # 9. Binary file skipped
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "bin.dat"
        p.write_bytes(b"\x00\x01\x02binary\x00stuff")
        r = sc.ScanResult()
        sc.scan_path(p, r)
        check("binary file skipped", r.files_scanned == 0)

    # 10. Real repo scan finds the known Tailscale IP in AGENTS.md (positive control)
    repo = Path(__file__).resolve().parents[2]
    agents = repo / "AGENTS.md"
    if agents.exists():
        r = sc.ScanResult()
        sc.scan_path(agents, r)
        check("AGENTS.md positive control (tailscale_ip present)",
              any(f.klass == "tailscale_ip" for f in r.findings))

    print("all scan_secrets tests passed")


if __name__ == "__main__":
    main()
