"""Fixes from the code scan: video delete only touches video folders, restarts ask before cutting off work,
leftover imports and model downloads are cleaned up, links are probed once, and bad requests get a reply."""
import json
import sys
import threading
import types
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from ielts_study import local_mt, media, pipeline, server, storage


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "LIBRARY_DIR", tmp_path)
    app = SimpleNamespace(dic=None, pipeline=SimpleNamespace(jobs={}))
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.make_handler(app))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", app
    httpd.shutdown()


def call(base, path, method="POST", body=b"{}"):
    req = Request(base + path, data=body, method=method, headers={"Origin": base, "Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read())
    except HTTPError as e:
        return e.code, json.loads(e.read())


@pytest.mark.parametrize("folder", ["writing", "speaking", "kept", "meanings"])
def test_deleting_a_video_never_removes_other_folders(base, tmp_path, folder):
    url, _ = base
    (tmp_path / folder).mkdir()
    (tmp_path / folder / "x.json").write_text("{}")
    status, _ = call(url, f"/api/video/{folder}", "DELETE")
    assert status == 404 and (tmp_path / folder / "x.json").exists()


def test_a_real_video_is_still_deleted(base, tmp_path, monkeypatch):
    url, _ = base
    monkeypatch.setattr(server, "load_vocab", lambda: [])
    monkeypatch.setattr(server.keep, "archive", lambda vdir, vocab: {"sentences": 0, "audio": 0})
    (tmp_path / "youtube-abc").mkdir()
    (tmp_path / "youtube-abc" / "data.json").write_text("{}")
    status, body = call(url, "/api/video/youtube-abc", "DELETE")
    assert status == 200 and body["ok"] and not (tmp_path / "youtube-abc").exists()


@pytest.mark.parametrize("path, body", [("/api/import", b'{"url": 5}'),
                                        ("/api/vocab", b'{"en": "cat", "sentenceIndex": "x"}')])
def test_a_malformed_request_gets_an_error_reply(base, path, body):
    status, reply = call(base[0], path, body=body)
    assert status == 400 and reply["error"]


def test_restart_asks_first_while_work_is_running(base, monkeypatch):
    url, app = base
    restarted = []
    monkeypatch.setattr(server, "restart_in_place", lambda: restarted.append(True))
    app.pipeline.jobs["j"] = SimpleNamespace(stage="transcribe")
    status, reply = call(url, "/api/restart")
    assert status == 409 and reply["busy"] and not restarted
    status, _ = call(url, "/api/restart", body=b'{"force": true}')
    assert status == 200
    app.pipeline.jobs["j"].stage = "done"
    assert "导入、翻译或压缩视频" not in server.busy_tasks(app)


def test_leftover_imports_are_removed_at_start(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "LIBRARY_DIR", tmp_path)
    (tmp_path / ".import-abc" / "ready").mkdir(parents=True)
    (tmp_path / ".import-abc" / "ready" / "video.mp4").write_bytes(b"x")
    (tmp_path / "youtube-abc").mkdir()
    pipeline.clean_staging()
    assert not (tmp_path / ".import-abc").exists() and (tmp_path / "youtube-abc").exists()


def test_an_interrupted_model_download_still_removes_the_originals(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    cache = hub / "models--tencent--HY-MT1.5-7B"
    monkeypatch.setattr(local_mt, "MODELS_DIR", tmp_path / "models")
    calls = {"n": 0}

    def snapshot_download(repo):
        cache.mkdir(parents=True, exist_ok=True)
        (cache / "weights.part").write_bytes(b"x")
        calls["n"] += 1
        if calls["n"] <= 8:  # the whole first try fails: the computer slept, say
            raise OSError("stalled")
        return str(cache)

    def convert(hf_path, mlx_path, **options):
        from pathlib import Path
        Path(mlx_path).mkdir(parents=True)
        (Path(mlx_path) / "config.json").write_text("{}")

    hf = types.ModuleType("huggingface_hub")
    hf.snapshot_download = snapshot_download
    hf.constants = SimpleNamespace(HF_HUB_CACHE=str(hub))
    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm.convert = convert
    monkeypatch.setitem(sys.modules, "huggingface_hub", hf)
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)

    local_mt._download()
    assert local_mt._state["status"] == "error" and cache.exists()
    local_mt._download()  # the retry finds the cache the first try left
    assert local_mt._state["status"] == "" and not cache.exists()
    assert not (tmp_path / "models" / ".hy-mt-download").exists()


def test_originals_that_were_already_there_are_kept(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    cache = hub / "models--tencent--HY-MT1.5-7B"
    cache.mkdir(parents=True)
    monkeypatch.setattr(local_mt, "MODELS_DIR", tmp_path / "models")

    def convert(hf_path, mlx_path, **options):
        from pathlib import Path
        Path(mlx_path).mkdir(parents=True)

    hf = types.ModuleType("huggingface_hub")
    hf.snapshot_download = lambda repo: str(cache)
    hf.constants = SimpleNamespace(HF_HUB_CACHE=str(hub))
    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm.convert = convert
    monkeypatch.setitem(sys.modules, "huggingface_hub", hf)
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    local_mt._download()
    assert cache.exists()


def test_a_link_is_probed_once_per_import(tmp_path, monkeypatch):
    def probe(url, log=None):
        raise AssertionError("probed again")

    monkeypatch.setattr(media, "probe", probe)
    monkeypatch.setattr(media, "download_audio", lambda url, out, log, progress: out / "video.mp3")
    video, sub = media.download("https://example.com/a.mp3", tmp_path, "720",
                                info={"_media_url": "https://example.com/a.mp3"})
    assert video.name == "video.mp3" and sub is None


def test_storage_reads_each_file_once(tmp_path, monkeypatch):
    f = tmp_path / "video.mp4"
    f.write_bytes(b"x")
    calls = []
    monkeypatch.setattr(storage, "media_info", lambda path: calls.append(path) or {"duration": 1.0, "height": 720})
    storage._info_cache.clear()
    assert storage.cached_media_info(f) == storage.cached_media_info(f) and len(calls) == 1
    f.write_bytes(b"xy")  # a shrink replaced it
    storage.cached_media_info(f)
    assert len(calls) == 2


def test_a_deleted_dictation_mistake_leaves_the_notebook(base, tmp_path, monkeypatch):
    url, _ = base
    monkeypatch.setattr(server.keep, "mistakes", lambda skip: [])
    video = tmp_path / "youtube-abc"
    video.mkdir()
    (video / "data.json").write_text(json.dumps({"title": "T", "cues": [{"text": "Hello there.", "start": 0, "end": 1}]}))
    (video / "dictation.json").write_text(json.dumps({"0": {"score": 0.4, "best": 0.4, "tries": 1, "at": 1}}))
    assert len(server.list_mistakes()) == 1
    status, _ = call(url, "/api/mistakes/dictation/youtube-abc/0", "DELETE")
    assert status == 200 and server.list_mistakes() == []
    assert json.loads((video / "dictation.json").read_text())["0"]["score"] == 0.4  # the attempt itself stays
    status, _ = call(url, "/api/mistakes/dictation/youtube-abc/5", "DELETE")
    assert status == 404


@pytest.mark.parametrize("old, new", [("/wordbook", "/review"), ("/sentences", "/speaking#saved")])
def test_retired_word_pages_redirect(base, old, new):
    from http.client import HTTPConnection

    url, _ = base
    conn = HTTPConnection(url.split("//")[1])
    conn.request("GET", old)
    r = conn.getresponse()
    assert r.status == 302 and r.getheader("Location") == new


def test_saved_sentences_are_a_shadowing_source(tmp_path, monkeypatch):
    from ielts_study import speaking, words

    monkeypatch.setattr(speaking, "LIBRARY_DIR", tmp_path)
    video = tmp_path / "youtube-abc"
    video.mkdir()
    (video / "data.json").write_text(json.dumps({"id": "youtube-abc", "video": "video.mp4", "cues": []}))
    (video / "video.mp4").write_bytes(b"x")
    saved = [{"id": "s1", "text": "From a video.", "videoId": "youtube-abc", "time": 3.0, "end": 5.5, "title": "T"},
             {"id": "s2", "text": "From an article.", "articleId": "a123", "title": "A"},
             {"id": "s3", "text": "Video gone.", "videoId": "youtube-gone", "time": 1, "end": 2}]
    monkeypatch.setattr(words, "load_sentences", lambda: saved)
    monkeypatch.setattr(speaking, "HISTORY_PATH", tmp_path / "history.json")
    out = speaking.sentences("saved")["sentences"]
    assert [s["id"] for s in out] == ["s3", "s2", "s1"]  # newest first
    by_id = {s["id"]: s for s in out}
    assert by_id["s1"]["media"] == "/media/youtube-abc/video.mp4" and by_id["s1"]["start"] == 3.0
    assert "media" not in by_id["s2"] and "media" not in by_id["s3"]  # read aloud instead
    assert all(s["source"] == "saved" for s in out)
