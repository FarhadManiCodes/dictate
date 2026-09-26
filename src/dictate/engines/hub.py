"""Fetch model files from Hugging Face into its standard cache, without huggingface_hub.

Uses the same layout (models--org--name/snapshots/<commit>/<file>), so files that
huggingface_hub downloaded before are found, and vice versa.
"""

import hashlib
import os
import re
import sys
import urllib.request
from pathlib import Path

CHUNK = 1 << 20
ENDPOINT = "https://huggingface.co"
COMMIT = re.compile(r"[0-9a-f]{40}")
SHA256 = re.compile(r"[0-9a-f]{64}")


class HubError(RuntimeError):
    pass


def cache_dir() -> Path:
    if hub := os.environ.get("HF_HUB_CACHE"):
        return Path(hub)
    home = os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface"
    return Path(home) / "hub"


def _offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on")


def fetch(repo: str, file: str, revision: str | None = None, sha256: str | None = None) -> str:
    """Return the local path of `file` in `repo`, downloading it if it isn't cached.

    `revision` is a commit or a branch (default main); a branch's latest commit is
    remembered in refs/<branch>. With `sha256`, a download that doesn't match is refused.
    """
    root = cache_dir() / f"models--{repo.replace('/', '--')}"
    revision = revision or "main"
    ref = None if COMMIT.fullmatch(revision) else root / "refs" / revision
    commit = revision if ref is None else (ref.read_text().strip() if ref.exists() else None)
    if commit and (cached := root / "snapshots" / commit / file).exists():
        return str(cached)
    if _offline():
        raise HubError(f"{repo}/{file} is not downloaded and HF_HUB_OFFLINE is set")
    return str(_download(root, repo, file, revision, ref, sha256))


class _FirstHeaders(urllib.request.HTTPRedirectHandler):
    """Keeps Hugging Face's own headers: large files redirect to a CDN that lacks them."""

    headers = None

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.headers = self.headers or headers
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(root: Path, repo: str, file: str, revision: str, ref: Path | None, sha256):
    url = f"{ENDPOINT}/{repo}/resolve/{revision}/{file}"
    first = _FirstHeaders()
    try:
        response = urllib.request.build_opener(first).open(url, timeout=30)
    except OSError as exc:
        raise HubError(f"could not download {url}: {exc}") from None
    with response:
        hf = first.headers or response.headers
        commit = revision if ref is None else hf.get("X-Repo-Commit")
        if not commit:
            raise HubError(f"{url}: no commit in the response")
        # Large (LFS) files carry their sha256 as the linked etag (small ones a git hash):
        # check even unpinned downloads.
        etag = hf.get("X-Linked-Etag", "").strip('"')
        sha256 = sha256 or (etag if SHA256.fullmatch(etag) else None)
        target = root / "snapshots" / commit / file
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        digest = hashlib.sha256()
        total = int(response.headers.get("Content-Length") or 0)
        try:
            with open(part, "wb") as out:
                done, shown = 0, -1
                while chunk := response.read(CHUNK):
                    out.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    shown = _progress(file, done, total, shown)
            if sha256 and digest.hexdigest() != sha256:
                raise HubError(f"{repo}/{file}: checksum mismatch")
            os.replace(part, target)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
    if ref is not None:
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(commit)
    return target


def _progress(file: str, done: int, total: int, shown: int) -> int:
    percent = 100 * done // total if total else -1
    if percent != shown and sys.stderr.isatty():
        end = "\n" if percent == 100 else ""
        print(f"\rDownloading {file}: {percent}%", end=end, file=sys.stderr, flush=True)
    return percent
