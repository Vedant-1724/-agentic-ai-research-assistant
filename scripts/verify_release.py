"""Verify the release evidence without executing an agent or external API."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "docs/release_manifest.json"
IGNORE = (".env", ".venv/probe.py", "artifacts/logs/probe.jsonl",
          "artifacts/chroma_db/chroma.sqlite3")
REQUIRED = (
    ".gitignore", ".env.example", "LICENSE", "README.md", "pyproject.toml",
    "requirements.txt", "requirements-dev.txt", "requirements-lock.txt",
    "requirements-api-lock.txt", "requirements-ui-lock.txt", "requirements-api.txt",
    "requirements-ui.txt", ".streamlit/config.toml", ".github/workflows/techmentor-offline.yml",
    "docs/PROJECT_DOCUMENTATION.md", "docs/example_trace.md", "docs/release_checklist.md", MANIFEST,
    "scripts/verify_release.py", "scripts/stage_live_acceptance.py",
)
SECRETS = ("GOOGLE_API_KEY", "GEMINI_API_KEY", "TAVILY_API_KEY",
           "LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
# Real-looking tokens outside test fixtures merit review; this is not a full secret scanner.
KEY_PATTERN = re.compile(rb"AIza[A-Za-z0-9_-]{35}|tvly-[A-Za-z0-9_-]{20,}|ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{30,}|-----BEGIN [A-Z ]*PRIVATE KEY-----")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def canonical(data):
    value = json.loads(data.decode("utf-8-sig"))
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def git(*args, allowed=(0,)):
    run = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    require(run.returncode in allowed, f"Git command failed: {args[0]}")
    return run


def read_worktree(name):
    path = ROOT / name
    require(path.is_file() and not path.is_symlink(), f"File missing or not regular: {name}")
    return path.read_bytes()


def verify_files(read, spec):
    for name, expected in spec["text"].items():
        require(sha(read(name)) == expected, f"Source or report fingerprint differs: {name}")
    for name, expected in spec["json"].items():
        require(canonical(read(name)) == expected, f"Canonical JSON fingerprint differs: {name}")
    for name in REQUIRED:
        require(len(read(name)) > 0, f"Required file is empty: {name}")
    print(f"PASS | {len(spec['text']) + len(spec['json'])} frozen and verified file fingerprints")
    for variant, count, pct in (("baseline", 21, 70), ("customised", 27, 90)):
        report = json.loads(read(f"artifacts/evaluation_results/{variant}_summary.json").decode("utf-8-sig"))
        m = report["metrics"]
        require(m["planned"] == m["attempted"] == 30 and m["passed"] == count
                and m["failed"] == 30 - count and m["not_run"] == m["pending_review"] == 0
                and m["final"] is True and m["pass_rate_percent"] == pct,
                f"Unexpected metrics: {variant}")
        print(f"PASS | {variant}: {count}/30 ({pct}%) reviewed passes, final report")
    print("PASS | required release files")


def check_ignore(spec):
    for name in IGNORE:
        require(git("check-ignore", "-q", "--no-index", "--", name, allowed=(0, 1)).returncode == 0,
                f"Private/generated path is not Git-ignored: {name}")
    for name in sorted(set(spec["json"]) | set(spec["text"]) | set(REQUIRED)):
        require(git("check-ignore", "-q", "--no-index", "--", name, allowed=(0, 1)).returncode == 1,
                f"Release file is Git-ignored: {name}")
    print("PASS | Git ignore protection and release visibility")


def index_entries():
    entries = {}
    for record in git("ls-files", "--stage", "-z").stdout.split(b"\0"):
        if not record:
            continue
        header, name = record.split(b"\t", 1)
        mode, oid, stage = header.decode("ascii").split()
        path = name.decode("utf-8")
        require(stage == "0" and mode in {"100644", "100755"}, f"Unmerged or nonregular index entry: {path}")
        entries[path] = oid
    return entries


def allowed_path(name, spec):
    if name in set(spec["text"]) | set(spec["json"]) | set(REQUIRED):
        return True
    path = PurePosixPath(name)
    parts = path.parts
    if not parts or any(x.startswith(".") or x == "__pycache__" for x in parts[1:]):
        return False
    if parts[0] in {"src", "tests", "scripts", "frontend"} and path.suffix == ".py":
        return True
    if name.startswith(".github/workflows/") and path.suffix in {".yml", ".yaml"}:
        return True
    # Other documents/files must be explicitly reviewed rather than staged blindly.
    if path.parent.as_posix() == "docs" and path.name in {
        "agent_tracing.md", "evaluation_dataset.md", "evaluation_framework.md",
        "stage12_manual_checks.md", "evaluation_report.md", "api.md", "frontend.md",
    }:
        return True
    return False


def configured_keys():
    values = [os.environ.get(key) for key in SECRETS]
    if (ROOT / ".env").is_file():
        from dotenv import dotenv_values
        local = dotenv_values(ROOT / ".env", interpolate=False)
        values.extend(local.get(key) for key in SECRETS)
    return tuple(v.encode("utf-8") for v in set(values) if isinstance(v, str) and len(v) >= 8)


def check_index(spec, *, full):
    entries = index_entries()
    for name in entries:
        require(allowed_path(name, spec), f"Review/remove unexpected Git index path: {name}")
    print("PASS | Git index contains no disallowed paths")
    if not full:
        return
    keys = configured_keys()
    blobs = {}
    for name, oid in entries.items():
        data = git("cat-file", "blob", oid).stdout
        require(len(data) <= 2_000_000, f"Review unexpectedly large staged file: {name}")
        require(not any(key in data for key in keys), f"Configured credential detected in staged file: {name}")
        if not name.startswith("tests/"):
            require(not KEY_PATTERN.search(data), f"Possible credential detected in staged file: {name}")
        blobs[name] = data
    def read_index(name):
        require(name in blobs, f"Required file not staged/tracked: {name}")
        return blobs[name]
    verify_files(read_index, spec)
    require(canonical(read_index(MANIFEST)) == canonical(read_worktree(MANIFEST)),
            "Release manifest differs between index and worktree")
    print(f"PASS | {len(entries)} indexed files checked for known keys and restricted paths")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--files-only", action="store_true", help="Verify released files without Git or .env access.")
    mode.add_argument("--staged", action="store_true", help="Audit the complete Git index before committing.")
    args = parser.parse_args()
    spec = json.loads(read_worktree(MANIFEST).decode("utf-8"))
    verify_files(read_worktree, spec)
    if not args.files_only:
        check_ignore(spec)
        check_index(spec, full=args.staged)
    print("RELEASE VERIFICATION PASSED | no external API called")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # Errors in this script contain paths/status only. Do not print raw subprocess output.
        print(f"RELEASE VERIFICATION STOPPED | {exc}", file=sys.stderr)
        raise SystemExit(1)
