#!/usr/bin/env python3
"""Refuses to mirror commits that would publish internal information.

    python3 .forgejo/mirror_check.py HEAD [--base BASE]

Checks every commit reachable from HEAD and not from BASE (the public mirror's current main; leave
it out for the first push, when the mirror has nothing): each commit's message, author and committer,
the path of every file in it, and the content of every file version those commits add.

Two kinds of rule:
- generic ones, written below: credential formats, and files that must never be published;
- the owner's own, from the environment. They are not in this file because rules that name internal
  hosts, paths or models would publish those names themselves.
    MIRROR_DENYLIST        one regular expression a line, case ignored; blank lines and lines that
                           start with # are skipped. Required: without it the check fails.
    MIRROR_ALLOWED_EMAILS  optional, one regular expression a line: every author and committer email
                           must match one of them in full.

A finding names the commit or file and the rule, but never the text that matched or what a denylist
rule says, so the log of a failed run does not repeat what it caught. Exit status: 0 nothing found,
1 something found, 2 the check could not run.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from fnmatch import fnmatch

SECRET_PATTERNS: list[tuple[str, re.Pattern[bytes]]] = [
    ("private key", re.compile(rb"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("GitHub token", re.compile(rb"\b(gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{50,})")),
    ("GitLab token", re.compile(rb"\bglpat-[A-Za-z0-9_-]{20,}")),
    ("OpenAI/Anthropic-style API key", re.compile(rb"\bsk-[A-Za-z0-9_-]{32,}")),
    ("Hugging Face token", re.compile(rb"\bhf_[A-Za-z0-9]{30,}")),
    ("AWS access key", re.compile(rb"\b(AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Slack token", re.compile(rb"\bxox[abposr]-[A-Za-z0-9-]{10,}")),
    ("JSON web token", re.compile(rb"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
]

# This machine's own files (see .gitignore): at the top of the repository only.
FORBIDDEN_TOP_LEVEL = ("config.toml", "llama-presets.ini", "strata-presets.ini", "state")
# Folders and file names that are never published, wherever they are.
FORBIDDEN_FOLDERS = ("__pycache__", ".venv", "venv", ".pytest_cache")
FORBIDDEN_NAMES = (
    "*.pyc", "*.pyo", "*.bak", "*.bak-*", "*.orig", "*.tmp", "*.swp",
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "id_rsa*", "id_ecdsa*", "id_ed25519*",
    ".install.conf", "settings.local.json",
)

MAX_REPORTED = 200


class CheckError(Exception):
    """The check could not run (bad setup or git failed); never a finding."""


@dataclass(frozen=True)
class Rules:
    denylist: list[re.Pattern[bytes]]
    allowed_emails: list[re.Pattern[str]]

    @classmethod
    def from_env(cls, env: dict[str, str]) -> Rules:
        denylist = _patterns(env.get("MIRROR_DENYLIST", ""), "MIRROR_DENYLIST", as_bytes=True)
        if not denylist:
            raise CheckError("MIRROR_DENYLIST is empty or not set: refusing to mirror without it")
        emails = _patterns(env.get("MIRROR_ALLOWED_EMAILS", ""), "MIRROR_ALLOWED_EMAILS", as_bytes=False)
        return cls(denylist, emails)

    def denied(self, data: bytes) -> list[tuple[int, int]]:
        """(rule number counted from 1, offset of the first match) for each denylist rule that matches."""
        hits = []
        for number, rule in enumerate(self.denylist, 1):
            match = rule.search(data)
            if match:
                hits.append((number, match.start()))
        return hits

    def email_allowed(self, email: str) -> bool:
        return not self.allowed_emails or any(p.fullmatch(email) for p in self.allowed_emails)


def _patterns(text: str, name: str, *, as_bytes: bool) -> list:
    patterns = []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            patterns.append(re.compile(line.encode() if as_bytes else line, re.IGNORECASE))
        except re.error:
            raise CheckError(f"{name} line {number} is not a valid regular expression") from None
    return patterns


def forbidden_path(path: str) -> str | None:
    """Why this path is never published, or None."""
    parts = path.split("/")
    if parts[0] in FORBIDDEN_TOP_LEVEL:
        return "this machine's own config or state"
    if any(part in FORBIDDEN_FOLDERS for part in parts[:-1]):
        return "a build or tool folder"
    if any(fnmatch(parts[-1], pattern) for pattern in FORBIDDEN_NAMES):
        return "a backup, cache, key or local settings file"
    return None


def secrets_in(data: bytes) -> list[tuple[str, int]]:
    return [(name, m.start()) for name, rule in SECRET_PATTERNS if (m := rule.search(data))]


def line_of(data: bytes, offset: int) -> int:
    return data.count(b"\n", 0, offset) + 1


class Repo:
    def __init__(self, path: str = "."):
        self.path = path

    def git(self, *args: str) -> bytes:
        result = subprocess.run(["git", "-C", self.path, *args], capture_output=True)
        if result.returncode != 0:
            raise CheckError(f"git {args[0]} failed: {result.stderr.decode(errors='replace').strip()}")
        return result.stdout

    def commits(self, revs: list[str]) -> list[dict[str, bytes]]:
        fields = ("sha", "author_name", "author_email", "committer_name", "committer_email", "message")
        out = self.git("log", "-z", "--format=%H%n%an%n%ae%n%cn%n%ce%n%B", *revs, "--")
        commits = []
        for record in out.split(b"\0"):
            if record.strip():
                commits.append(dict(zip(fields, record.split(b"\n", len(fields) - 1))))
        return commits

    def paths(self, sha: str) -> list[str]:
        out = self.git("ls-tree", "-r", "-z", "--name-only", sha)
        return [p.decode(errors="surrogateescape") for p in out.split(b"\0") if p]

    def new_blobs(self, revs: list[str]) -> list[tuple[str, str]]:
        """(sha, a path it is at) for each file version reachable from revs."""
        listed = self.git("rev-list", "--objects", *revs).decode(errors="surrogateescape").splitlines()
        named = [line.split(" ", 1) for line in listed if " " in line]
        if not named:
            return []
        kinds = self.git_input("cat-file", "--batch-check=%(objecttype)", data="\n".join(s for s, _ in named))
        return [(sha, path) for (sha, path), kind in zip(named, kinds.decode().split()) if kind == "blob"]

    def git_input(self, *args: str, data: str) -> bytes:
        result = subprocess.run(["git", "-C", self.path, *args], input=data.encode(), capture_output=True)
        if result.returncode != 0:
            raise CheckError(f"git {args[0]} failed: {result.stderr.decode(errors='replace').strip()}")
        return result.stdout

    def read_blobs(self, shas: list[str]):
        """Yield (sha, content) for each blob, read through one git process."""
        if not shas:
            return
        out = self.git_input("cat-file", "--batch", data="\n".join(shas))
        pos = 0
        for _ in shas:
            header_end = out.index(b"\n", pos)
            sha, _kind, size = out[pos:header_end].split()
            start = header_end + 1
            yield sha.decode(), out[start:start + int(size)]
            pos = start + int(size) + 1


def check(repo: Repo, head: str, base: str | None, rules: Rules) -> tuple[list[str], int, int]:
    """Findings, commits checked, file versions checked."""
    revs = [head] + ([f"^{base}"] if base else [])
    findings: list[str] = []
    commits = repo.commits(revs)

    for commit in commits:
        short = commit["sha"][:10].decode()
        for role in ("author", "committer"):
            name, email = commit[f"{role}_name"], commit[f"{role}_email"]
            for number, _ in rules.denied(name + b"\n" + email):
                findings.append(f"commit {short}: {role} name or email matches denylist rule {number}")
            if not rules.email_allowed(email.decode(errors="replace")):
                findings.append(f"commit {short}: {role} email is not in MIRROR_ALLOWED_EMAILS")
        message = commit["message"]
        for number, offset in rules.denied(message):
            findings.append(f"commit {short}: message line {line_of(message, offset)} matches denylist rule {number}")
        for kind, offset in secrets_in(message):
            findings.append(f"commit {short}: message line {line_of(message, offset)} looks like a {kind}")

        for path in repo.paths(commit["sha"].decode()):
            if path_hits := rules.denied(path.encode(errors="surrogateescape")):
                numbers = ", ".join(str(n) for n, _ in path_hits)
                findings.append(f"commit {short}: a file path matches denylist rule {numbers}")
            elif reason := forbidden_path(path):
                findings.append(f"commit {short}: {path} is {reason}")

    blobs = repo.new_blobs(revs)
    paths = dict(blobs)
    for sha, data in repo.read_blobs([sha for sha, _ in blobs]):
        path = paths[sha]
        shown = "a file whose path is denied" if rules.denied(path.encode(errors="surrogateescape")) else path
        where = f"{shown} (blob {sha[:10]})"
        for number, offset in rules.denied(data):
            findings.append(f"{where} line {line_of(data, offset)}: matches denylist rule {number}")
        for kind, offset in secrets_in(data):
            findings.append(f"{where} line {line_of(data, offset)}: looks like a {kind}")

    return list(dict.fromkeys(findings)), len(commits), len(blobs)


def main(argv: list[str] | None = None, env: dict[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("head", help="the commit to be mirrored, e.g. main")
    parser.add_argument("--base", help="the mirror's current main; omit when the mirror is empty")
    parser.add_argument("--repo", default=".", help="the repository to check (default: here)")
    args = parser.parse_args(argv)
    try:
        rules = Rules.from_env(os.environ if env is None else env)
        findings, n_commits, n_blobs = check(Repo(args.repo), args.head, args.base, rules)
    except CheckError as error:
        print(f"mirror check could not run: {error}", file=sys.stderr)
        return 2

    if not findings:
        print(f"Mirror check: {n_commits} commits and {n_blobs} file versions checked, nothing found.")
        return 0
    print(f"Mirror check FAILED: {len(findings)} findings in {n_commits} commits / {n_blobs} file versions.")
    for finding in findings[:MAX_REPORTED]:
        print(f"  {finding}")
    if len(findings) > MAX_REPORTED:
        print(f"  ... and {len(findings) - MAX_REPORTED} more")
    print("To see where a file version was added: git log --all --find-object=<blob>")
    return 1


if __name__ == "__main__":
    sys.exit(main())
