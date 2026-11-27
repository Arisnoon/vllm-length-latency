#!/usr/bin/env python3
"""Scan (and optionally redact) everything git would publish for secrets and personal data.

    python3 scripts/check_no_secrets.py            # report only; exit 1 if anything is found
    python3 scripts/check_no_secrets.py --redact   # also rewrite user-specific absolute paths

Scope: the files `git ls-files --cached --others --exclude-standard` lists, i.e. what
`git add -A` would stage. Ignored files (.venv, models, raw downloads) are not scanned.

Checks
  * private keys, API tokens and credential-looking assignments
  * e-mail addresses (allow-list: noreply addresses and addresses inside citations)
  * the local user name, home directory and host name

`--redact` only touches the last category, replacing the repository's absolute path
with `<REPO>` and the home directory with `<HOME>` in text files. Latency numbers,
request logs and every measured value are left byte-for-byte alone.
"""
from __future__ import annotations

import argparse
import getpass
import os
import re
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 64 * 2**20

SECRET_PATTERNS = {
    "private key block": re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    "Hugging Face token": re.compile(r"\bhf_[A-Za-z0-9]{30,}\b"),
    "OpenAI-style key": re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b"),
    "Anthropic key": re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{20,}\b"),
    "GitHub token": re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{30,}\b"),
    "AWS access key id": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "Slack token": re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"),
    "Google API key": re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    "JWT": re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"),
    "credential assignment": re.compile(
        r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|password|passwd)\b"
        r"\s*[:=]\s*['\"][^'\"\s]{8,}['\"]"),
    "URL with embedded credentials": re.compile(r"\b[a-z][a-z0-9+.\-]*://[^/\s:@]+:[^/\s:@]+@"),
}
EMAIL = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
EMAIL_ALLOW = re.compile(r"(?i)noreply|no-reply|example\.(com|org)|@users\.noreply|git@github\.com")
BINARY_SUFFIXES = {".png", ".pdf", ".zip", ".safetensors", ".gz", ".ico", ".jpg", ".jpeg", ".woff", ".woff2"}
# third-party text we fetch verbatim (licences, upstream code) may legitimately contain author e-mails
EMAIL_SKIP_DIRS = ("data/raw/",)
EMAIL_SKIP_FILES = ("references.bib", "uv.lock")


def publishable_files() -> list[Path]:
    """Files `git add -A` would stage (tracked, or untracked and not ignored), as absolute paths."""
    out = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                         cwd=ROOT, capture_output=True, check=True).stdout
    return [ROOT / p.decode() for p in out.split(b"\0") if p]


def identity_patterns() -> dict[str, re.Pattern]:
    """Patterns for this machine's home directory path, user name and host name.

    The user name is only included if it has at least 3 characters, and the host name
    only if it has at least 4 and is not 'localhost'.
    """
    user = getpass.getuser()
    home = str(Path.home())
    host = socket.gethostname()
    pats = {"home directory path": re.compile(re.escape(home) + r"(?![A-Za-z0-9_])")}
    if len(user) >= 3:
        pats["local user name"] = re.compile(r"(?<![A-Za-z0-9_])" + re.escape(user) + r"(?![A-Za-z0-9_])")
    if len(host) >= 4 and host.lower() not in ("localhost",):
        pats["host name"] = re.compile(re.escape(host), re.I)
    return pats


def main() -> int:
    """Scan the publishable files and print what was found; returns 1 if anything was, else 0.

    Text files are checked for SECRET_PATTERNS, for e-mail addresses not on the
    allow-list (data/raw/, references.bib and uv.lock are not checked for e-mails) and
    for the local identity strings. Binary suffixes, non-files and files with a NUL byte
    in their first 4 KiB are skipped; files over 64 MiB are reported, not scanned. With
    --redact, each file except this script first has the repository path replaced by
    <REPO> and the home directory by <HOME>, written back in place. At most --max-show
    locations are printed per finding.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--redact", action="store_true", help="rewrite user-specific absolute paths in place")
    ap.add_argument("--max-show", type=int, default=6)
    a = ap.parse_args()
    ident = identity_patterns()
    home = str(Path.home())
    # order matters: the repository path usually lies inside the home directory, so it is
    # replaced first (otherwise it would become "<HOME>/..." instead of "<REPO>")
    repl = [(str(ROOT), "<REPO>"), (home, "<HOME>")]
    findings: dict[str, list[str]] = {}
    redacted = 0
    files = publishable_files()
    for path in files:
        rel = str(path.relative_to(ROOT))
        if path.suffix.lower() in BINARY_SUFFIXES or not path.is_file():
            continue
        if path.stat().st_size > MAX_BYTES:
            findings.setdefault("file too large to scan", []).append(rel)
            continue
        raw = path.read_bytes()
        # a NUL byte in the first 4 KiB: binary content, not scanned
        if b"\0" in raw[:4096]:
            continue
        text = raw.decode("utf-8", errors="replace")
        if a.redact and rel != "scripts/check_no_secrets.py":
            new = text
            for old, sub in repl:
                new = new.replace(old, sub)
            if new != text:
                path.write_text(new, encoding="utf-8")
                text = new
                redacted += 1
        for name, pat in SECRET_PATTERNS.items():
            for m in pat.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                findings.setdefault(name, []).append(f"{rel}:{line}")
        if not rel.startswith(EMAIL_SKIP_DIRS) and rel not in EMAIL_SKIP_FILES:
            for m in EMAIL.finditer(text):
                if not EMAIL_ALLOW.search(m.group(0)):
                    line = text.count("\n", 0, m.start()) + 1
                    findings.setdefault("e-mail address", []).append(f"{rel}:{line}")
        for name, pat in ident.items():
            for m in pat.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                findings.setdefault(name, []).append(f"{rel}:{line}")
    print(f"scanned {len(files)} publishable files" + (f"; redacted paths in {redacted} files" if a.redact else ""))
    if not findings:
        print("OK: no secrets, e-mail addresses or local identity strings found")
        return 0
    for name, locs in sorted(findings.items()):
        print(f"FOUND {name}: {len(locs)} occurrence(s)")
        for loc in locs[:a.max_show]:
            print("   ", loc)
        if len(locs) > a.max_show:
            print(f"    ... and {len(locs) - a.max_show} more")
    return 1


if __name__ == "__main__":
    sys.exit(main())
