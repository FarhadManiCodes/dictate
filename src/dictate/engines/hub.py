"""Fetch model files from Hugging Face into its standard cache, without huggingface_hub.

Uses the same layout (models--org--name/snapshots/<commit>/<file>), so files that
huggingface_hub downloaded before are found, and vice versa.
"""

import fcntl
import hashlib
import http.client
import os
import re
import sys
import urllib.parse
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
        return Path(hub).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    home = os.environ.get("HF_HOME") or f"{xdg}/huggingface"
    return Path(home).expanduser() / "hub"


def _offline() -> bool:
    return os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on")


def fetch(repo: str, file: str, revision: str | None = None, sha256: str | None = None) -> str:
    """Return the local path of `file` in `repo`, downloading it if it isn't cached.

    `revision` is a commit or a branch (default main); a branch's latest commit is
    remembered in refs/<branch>. With `sha256`, a download that doesn't match is refused.
    The check runs at download time only: a cached file is trusted, since downloads
    are atomic (.part, checked, then renamed) and hashing ~1 GB per dictation is slow.
    """
    root = cache_dir() / f"models--{repo.replace('/', '--')}"
    revision = revision or "main"
    ref = None if COMMIT.fullmatch(revision) else root / "refs" / revision
    commit = revision if ref is None else _read_ref(ref)
    if commit and (cached := root / "snapshots" / commit / file).exists():
        return str(cached)
    if _offline():
        raise HubError(f"{repo}/{file} is not downloaded and HF_HUB_OFFLINE is set")
    # A known commit keeps a model and its companion files from the same revision.
    return str(_download(root, repo, file, commit or revision, ref, sha256))


def _read_ref(ref: Path) -> str | None:
    commit = ref.read_text().strip() if ref.exists() else ""
    return commit if COMMIT.fullmatch(commit) else None


class _HubHeaders(urllib.request.HTTPRedirectHandler):
    """Keeps the Hub's own headers: large files redirect to a CDN that lacks them."""

    headers = None

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if "X-Repo-Commit" in headers:
            self.headers = headers
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download(root: Path, repo: str, file: str, revision: str, ref: Path | None, sha256):
    quoted = f"{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(file)}"
    url = f"{ENDPOINT}/{repo}/resolve/{quoted}"
    hub = _HubHeaders()
    try:
        response = urllib.request.build_opener(hub).open(url, timeout=30)
    except (OSError, http.client.HTTPException) as exc:
        raise HubError(f"could not download {url}: {exc}") from None
    with response:
        headers = hub.headers or response.headers
        commit = revision if COMMIT.fullmatch(revision) else headers.get("X-Repo-Commit", "")
        if not COMMIT.fullmatch(commit):
            raise HubError(f"{url}: no valid commit in the response")
        # Large (LFS) files carry their sha256 as the linked etag (small ones a git hash):
        # check even unpinned downloads.
        etag = headers.get("X-Linked-Etag", "").strip('"')
        expected = sha256 or (etag if SHA256.fullmatch(etag) else None)
        target = root / "snapshots" / commit / file
        target.parent.mkdir(parents=True, exist_ok=True)
        # One download at a time: a second session waits, then finds the file. Locks live
        # outside the snapshot, in .locks/ like huggingface_hub's.
        locks = root.parent / ".locks" / root.name
        locks.mkdir(parents=True, exist_ok=True)
        with open(locks / f"{commit}-{file.replace('/', '--')}.lock", "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.exists():
                _write(response, target, expected, f"{repo}/{file}")
    if ref is not None:
        ref.parent.mkdir(parents=True, exist_ok=True)
        ref.write_text(commit)
    return target


def _write(response, target: Path, sha256: str | None, name: str) -> None:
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
                shown = _progress(target.name, done, total, shown)
            out.flush()
            os.fsync(out.fileno())
        if total and done != total:
            raise HubError(f"{name}: download cut short ({done} of {total} bytes)")
        if sha256 and digest.hexdigest() != sha256:
            raise HubError(f"{name}: checksum mismatch")
        os.replace(part, target)
    except (OSError, http.client.HTTPException) as exc:
        part.unlink(missing_ok=True)
        raise HubError(f"{name}: download failed: {exc}") from None
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def _progress(file: str, done: int, total: int, shown: int) -> int:
    percent = 100 * done // total if total else -1
    if percent != shown and sys.stderr.isatty():
        end = "\n" if percent == 100 else ""
        print(f"\rDownloading {file}: {percent}%", end=end, file=sys.stderr, flush=True)
    return percent
