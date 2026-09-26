import hashlib
import http.server
import threading
from pathlib import Path

import pytest

from dictate.engines import hub

COMMIT = "a" * 40
MODEL = b"weights" * 1000
SMALL = b'{"x": 1}'


class FakeHub(http.server.BaseHTTPRequestHandler):
    """Like huggingface.co: LFS files redirect to a CDN, which lacks the repo headers."""

    requests: list[str] = []
    model = MODEL

    def do_GET(self):
        FakeHub.requests.append(self.path)
        if "/resolve/" in self.path and self.path.endswith("/model.bin"):
            self.send_response(302)
            self.send_header("Location", "/cdn/model.bin")
            self.send_header("X-Repo-Commit", COMMIT)
            self.send_header("X-Linked-Etag", f'"{hashlib.sha256(MODEL).hexdigest()}"')
            self.end_headers()
        elif self.path == "/cdn/model.bin":
            self._send(FakeHub.model)
        elif self.path.endswith("/config.json"):
            self._send(SMALL, {"X-Repo-Commit": COMMIT, "X-Linked-Etag": '"' + "b" * 40 + '"'})
        else:
            self.send_error(404)

    def _send(self, body, headers=()):
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        for name, value in dict(headers).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def server(monkeypatch, tmp_path):
    httpd = http.server.HTTPServer(("127.0.0.1", 0), FakeHub)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    FakeHub.requests = []
    FakeHub.model = MODEL
    monkeypatch.setattr(hub, "ENDPOINT", f"http://127.0.0.1:{httpd.server_port}")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    yield tmp_path / "hub" / "models--org--name"
    httpd.shutdown()


def test_unpinned_download_follows_main_and_is_cached(server):
    path = hub.fetch("org/name", "model.bin")
    assert path == str(server / "snapshots" / COMMIT / "model.bin")
    assert (server / "refs" / "main").read_text() == COMMIT
    assert Path(path).read_bytes() == MODEL
    requests = len(FakeHub.requests)
    assert hub.fetch("org/name", "model.bin") == path
    assert len(FakeHub.requests) == requests  # a cache hit asks nothing


def test_pinned_commit_is_served_from_cache_offline(server, monkeypatch):
    hub.fetch("org/name", "model.bin", COMMIT)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert hub.fetch("org/name", "model.bin", COMMIT).endswith("model.bin")


def test_offline_miss_is_a_clear_error(server, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with pytest.raises(hub.HubError, match="HF_HUB_OFFLINE"):
        hub.fetch("org/name", "model.bin", COMMIT)
    assert FakeHub.requests == []


def test_huggingface_hub_symlinked_snapshot_is_used(server):
    blob = server / "blobs" / "abc"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(MODEL)
    link = server / "snapshots" / COMMIT / "model.bin"
    link.parent.mkdir(parents=True)
    link.symlink_to("../../blobs/abc")
    assert hub.fetch("org/name", "model.bin", COMMIT) == str(link)
    assert FakeHub.requests == []


def test_corrupt_download_is_refused_and_leaves_nothing(server):
    FakeHub.model = MODEL[:-1] + b"X"  # doesn't match the linked etag
    with pytest.raises(hub.HubError, match="checksum"):
        hub.fetch("org/name", "model.bin")
    snapshot = server / "snapshots" / COMMIT
    assert list(snapshot.iterdir()) == []
    assert not (server / "refs" / "main").exists()


def test_a_pinned_sha256_is_enforced(server):
    with pytest.raises(hub.HubError, match="checksum"):
        hub.fetch("org/name", "model.bin", COMMIT, sha256="0" * 64)


def test_small_files_with_a_git_etag_download(server):
    path = hub.fetch("org/name", "config.json")
    assert Path(path).read_bytes() == SMALL


def test_missing_file_is_a_clear_error(server):
    with pytest.raises(hub.HubError, match="could not download"):
        hub.fetch("org/name", "nope.bin")
