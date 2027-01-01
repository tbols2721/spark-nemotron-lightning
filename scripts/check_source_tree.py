"""Fail-closed, redacted source-only inventory check (not comprehensive DLP)."""
from pathlib import Path
import re
import subprocess
import sys

ALLOWED = {".gitignore", "README.md", "AGENTS.md", "PIPELINE.md", "docs/architecture.md", "docs/sources.md",
           "spark_nemotron_lightning/__init__.py", "spark_nemotron_lightning/__main__.py",
           "spark_nemotron_lightning/reference.py", "tests/test_reference.py", "tests/test_cli.py",
           "tests/test_source_tree.py", "tests/test_sm121_preflight.py", "tests/sm121_fp4_verify.py",
           "native/fp4_sm121.cu", "docs/sm121-fp4-validation.md",
           "scripts/check_source_tree.py", "scripts/secret-scan.sh", ".github/workflows/check.yml"}
SECRET_PATTERNS = (
    re.compile(rb"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----"),
    re.compile(rb"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})\b"),
    re.compile(rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(rb"\b(?:hf_[A-Za-z0-9]{30,}|sk-(?:proj-)?[A-Za-z0-9_-]{24,})\b"),
    re.compile(rb"(?i)(?:api[_-]?key|secret[_-]?key|access[_-]?token)\s*[:=]\s*['\"][A-Za-z0-9_./+-]{20,}['\"]"),
)


def check_content(data):
    if len(data) > 256 * 1024 or b"\x00" in data:
        return False
    try:
        data.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return not any(pattern.search(data) for pattern in SECRET_PATTERNS)


def main():
    root = Path(__file__).resolve().parents[1]
    try:
        def git(*args):
            return subprocess.run(["git", "-C", str(root), *args],
                                  capture_output=True, check=True, timeout=10).stdout

        records = [item for item in git("ls-files", "--stage", "-z").split(b"\0") if item]
        files = {}
        for record in records:
            metadata, name = record.split(b"\t", 1)
            mode, oid, stage = metadata.split()
            path = name.decode("utf-8")
            if (mode not in (b"100644", b"100755") or stage != b"0" or
                    not re.fullmatch(rb"(?:[0-9a-f]{40}|[0-9a-f]{64})", oid) or path in files):
                raise ValueError("unsupported index entry")
            files[path] = oid.decode("ascii")
        # Scan exactly staged blobs (the clean checkout index in CI), not a
        # mutable working-tree copy or a symlink target. Never echo data/paths.
        if set(files) != ALLOWED:
            raise ValueError("unexpected or missing tracked source path")
        for oid in files.values():
            if git("cat-file", "-t", oid).strip() != b"blob":
                raise ValueError("unsupported index object")
            size = int(git("cat-file", "-s", oid))
            if not 0 <= size <= 256*1024:
                raise ValueError("unsupported tracked file size")
            data = git("cat-file", "blob", oid)
            if len(data) != size or not check_content(data):
                raise ValueError("tracked source is not safe text, or secret signature found")
    except (OSError, ValueError, subprocess.SubprocessError):
        print("Source inventory or secret signature check failed (content redacted).", file=sys.stderr)
        return 1
    print(f"Source inventory: {len(files)} expected text files; no matched secret signatures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
