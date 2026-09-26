import hashlib
import http.server
import subprocess
import sys
import threading
import time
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
    cut_short = False
    slow = 0.0

    def do_GET(self):
        FakeHub.requests.append(self.path)
        if self.path.startswith("/old-org/"):  # a renamed repo: a same-host hop first
            self.send_response(307)
            self.send_header("Location", self.path.replace("/old-org/", "/org/"))
            self.end_headers()
        elif "/resolve/" in self.path and self.path.endswith("/model.bin"):
            self.send_response(302)
            self.send_header("Location", "/cdn/model.bin")
            self.send_header("X-Repo-Commit", COMMIT)
            self.send_header("X-Linked-Etag", f'"{hashlib.sha256(MODEL).hexdigest()}"')
            self.end_headers()
        elif self.path == "/cdn/model.bin":
            self._send(FakeHub.model)
        elif self.path.endswith("/config.json") or self.path.endswith("/sub/extra.json"):
            # Like the Hub: small files 307 to a resolve cache, with a git etag.
            self.send_response(307)
            self.send_header("Location", "/api/resolve-cache/small")
            self.send_header("X-Repo-Commit", COMMIT)
            self.send_header("X-Linked-Etag", '"' + "b" * 40 + '"')
            self.end_headers()
        elif self.path == "/api/resolve-cache/small":
            self._send(SMALL)
        else:
            self.send_error(404)

    def _send(self, body):
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if FakeHub.cut_short:
            body = body[:10]
        for i in range(0, len(body), 1000):
            self.wfile.write(body[i : i + 1000])
            time.sleep(FakeHub.slow)

    def log_message(self, *args):
        pass


@pytest.fixture
def server(monkeypatch, tmp_path):
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeHub)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    FakeHub.requests = []
    FakeHub.model = MODEL
    FakeHub.cut_short = False
    FakeHub.slow = 0.0
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setattr(hub, "ENDPOINT", f"http://127.0.0.1:{httpd.server_port}")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    yield tmp_path / "hub" / "models--org--name"
    httpd.shutdown()
    httpd.server_close()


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


def test_a_body_cut_short_is_not_cached(server):
    FakeHub.cut_short = True
    with pytest.raises(hub.HubError, match="cut short"):
        hub.fetch("org/name", "model.bin")
    assert list((server / "snapshots" / COMMIT).iterdir()) == []


def test_a_renamed_repo_hop_keeps_the_hub_headers(server):
    path = hub.fetch("old-org/name", "model.bin")
    assert Path(path).read_bytes() == MODEL  # commit found, etag checked


def test_files_in_subfolders(server):
    path = hub.fetch("org/name", "sub/extra.json")
    assert path.endswith(f"snapshots/{COMMIT}/sub/extra.json")


def test_a_known_ref_downloads_from_its_commit(server):
    ref = server / "refs" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text(COMMIT)
    hub.fetch("org/name", "model.bin")
    assert FakeHub.requests[0] == f"/org/name/resolve/{COMMIT}/model.bin"


FETCH = """
import sys
from pathlib import Path
from dictate.engines import hub
hub.ENDPOINT = sys.argv[1]
print(Path(hub.fetch("org/name", "model.bin")).read_bytes() == hub_model, flush=True)
"""


def test_two_processes_downloading_at_once_both_get_a_whole_file(server):
    FakeHub.slow = 0.15  # ~1 s per download, so the two surely overlap
    script = f"hub_model = {MODEL!r}\n{FETCH}"
    children = [
        subprocess.Popen([sys.executable, "-c", script, hub.ENDPOINT], stdout=subprocess.PIPE)
        for _ in range(2)
    ]
    outputs = [child.communicate(timeout=60)[0].strip() for child in children]
    assert outputs == [b"True", b"True"]
    assert FakeHub.requests.count("/cdn/model.bin") == 2  # both really downloaded
    assert Path(hub.fetch("org/name", "model.bin")).read_bytes() == MODEL
