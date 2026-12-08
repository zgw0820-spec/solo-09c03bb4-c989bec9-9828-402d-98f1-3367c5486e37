"""FastAPI 接口测试：上传、样片、帧图像、致命错误后继续检查。"""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"

client = TestClient(app)


def sample_bytes(name: str) -> bytes:
    return (SAMPLES / name).read_bytes()


def upload(name: str, data: bytes):
    return client.post(
        "/api/inspect",
        files={"file": (name, data, "image/apng")},
    )


# ---------------------------------------------------------------------------
# 基础路由
# ---------------------------------------------------------------------------

def test_healthz() -> None:
    r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_index_and_static() -> None:
    r = client.get("/")
    assert r.status_code == 200
    assert "APNG 验片台" in r.text
    r2 = client.get("/static/app.js")
    assert r2.status_code == 200
    assert "applyReport" in r2.text
    r3 = client.get("/static/styles.css")
    assert r3.status_code == 200


def test_samples_list() -> None:
    r = client.get("/api/samples")
    assert r.status_code == 200
    ids = {s["id"] for s in r.json()["samples"]}
    assert {"normal.apng", "truncated.apng", "damaged_restore.apng", "bad_signature.apng"} <= ids


def test_sample_download_and_path_guard() -> None:
    r = client.get("/api/samples/normal.apng/download")
    assert r.status_code == 200
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert client.get("/api/samples/../etc/passwd/download").status_code in (400, 404)
    assert client.get("/api/samples/missing.apng/download").status_code == 404


# ---------------------------------------------------------------------------
# 正常上传与帧图像
# ---------------------------------------------------------------------------

def test_upload_normal_report_and_images() -> None:
    r = upload("normal.apng", sample_bytes("normal.apng"))
    assert r.status_code == 200, r.text
    body = r.json()
    aid = body["analysis_id"]
    report = body["report"]
    assert report["summary"]["total_frames"] == 5
    assert report["summary"]["damaged_frames"] == 0

    # 报告可回取。
    r2 = client.get(f"/api/analysis/{aid}")
    assert r2.status_code == 200
    assert r2.json()["report"]["filename"] == "normal.apng"

    # 逐帧取整幅合成 PNG。
    for i in range(5):
        ri = client.get(f"/api/analysis/{aid}/frames/{i}/image?mode=display")
        assert ri.status_code == 200, f"frame {i} image: {ri.text}"
        assert ri.headers["content-type"] == "image/png"
        assert ri.content[:8] == b"\x89PNG\r\n\x1a\n"
        img = Image.open(io.BytesIO(ri.content))
        assert img.size == (360, 240)

    # post 模式与原始帧像素。
    assert client.get(f"/api/analysis/{aid}/frames/2/image?mode=post").status_code == 200
    raw = client.get(f"/api/analysis/{aid}/frames/1/raw")
    assert raw.status_code == 200
    assert raw.content[:8] == b"\x89PNG\r\n\x1a\n"
    raw_img = Image.open(io.BytesIO(raw.content))
    assert raw_img.size == (100, 72)  # 帧 #1 的 fcTL 区域

    # 非法 mode / 越界帧 / 未知会话。
    assert client.get(f"/api/analysis/{aid}/frames/0/image?mode=bogus").status_code == 400
    assert client.get(f"/api/analysis/{aid}/frames/99/image").status_code == 404
    assert client.get("/api/analysis/nope/frames/0/image").status_code == 404


# ---------------------------------------------------------------------------
# 致命错误：签名 / 截断，且下一份照常
# ---------------------------------------------------------------------------

def test_truncated_upload_returns_400_and_next_sample_works() -> None:
    r = upload("truncated.apng", sample_bytes("truncated.apng"))
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["code"] == "truncated_chunk"
    assert err["chunk"] == "fdAT"
    assert err["missing"] > 0

    # 紧接着上传正常样片，必须成功（请求间无全局污染）。
    r2 = upload("normal.apng", sample_bytes("normal.apng"))
    assert r2.status_code == 200, r2.text
    assert r2.json()["report"]["summary"]["total_frames"] == 5

    # 坏签名同样报错。
    r3 = upload("bad_signature.apng", sample_bytes("bad_signature.apng"))
    assert r3.status_code == 400
    assert r3.json()["error"]["code"] == "bad_signature"

    # 再走一次样片端点的截断负例。
    r4 = client.post("/api/inspect/sample/truncated.apng")
    assert r4.status_code == 400
    assert r4.json()["error"]["code"] == "truncated_chunk"


def test_empty_upload_rejected() -> None:
    r = upload("empty.apng", b"")
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "empty_file"


# ---------------------------------------------------------------------------
# 关键叙事样片（样片端点）
# ---------------------------------------------------------------------------

def test_damaged_restore_sample_endpoint_flow() -> None:
    r = client.post("/api/inspect/sample/damaged_restore.apng")
    assert r.status_code == 200, r.text
    aid = r.json()["analysis_id"]
    report = r.json()["report"]
    frames = report["frames"]
    assert frames[1]["status"] == "damaged"
    assert frames[1]["error"]["stage"] == "inflate"
    assert frames[1]["unknown_display"] == [
        {"x": 60, "y": 48, "width": 150, "height": 104}
    ]
    # 帧 #2 播放态完整；还原后局部坏区复现。
    assert frames[2]["unknown_display"] == []
    assert frames[2]["unknown_post"] == [
        {"x": 60, "y": 48, "width": 150, "height": 104}
    ]

    disp = client.get(f"/api/analysis/{aid}/frames/2/image?mode=display")
    assert disp.status_code == 200
    img_d = Image.open(io.BytesIO(disp.content)).convert("RGBA")
    assert img_d.getpixel((66, 54)) == (13, 128, 128, 255)

    post = client.get(f"/api/analysis/{aid}/frames/2/image?mode=post")
    assert post.status_code == 200
    img_p = Image.open(io.BytesIO(post.content)).convert("RGBA")
    px = img_p.getpixel((66, 54))
    assert px[0] > 200 and 150 < px[1] < 220 and px[2] < 90  # 未知斜纹

    # 坏帧的原始像素端点返回 409 与原因。
    raw = client.get(f"/api/analysis/{aid}/frames/1/raw")
    assert raw.status_code == 409
    assert "像素块校验失败" in str(raw.json())

    # 坏帧自身的预览图仍可取出（带未知蒙版）。
    f1_img = client.get(f"/api/analysis/{aid}/frames/1/image?mode=display")
    assert f1_img.status_code == 200
    img1 = Image.open(io.BytesIO(f1_img.content)).convert("RGBA")
    assert img1.getpixel((66, 54))[0] > 200


def test_sample_endpoint_unknown_id() -> None:
    r = client.post("/api/inspect/sample/does-not-exist.apng")
    assert r.status_code == 404


# ---------------------------------------------------------------------------
# 代播版 APNG 下载
# ---------------------------------------------------------------------------

def test_standin_download_for_normal_and_short_samples() -> None:
    for name, frames, plays, size in (
        ("normal.apng", 5, 0, (360, 240)),
        ("short_recover.apng", 8, 1, (200, 140)),
    ):
        r = client.post(f"/api/inspect/sample/{name}")
        assert r.status_code == 200, r.text
        aid = r.json()["analysis_id"]

        dl = client.get(f"/api/analysis/{aid}/standin.apng")
        assert dl.status_code == 200, dl.text
        assert dl.headers["content-type"] == "image/apng"
        assert "attachment" in dl.headers["content-disposition"]
        assert dl.content[:8] == b"\x89PNG\r\n\x1a\n"

        img = Image.open(io.BytesIO(dl.content))
        assert img.size == size
        assert img.n_frames == frames
        assert img.info.get("loop", 0) == plays

        # 逐帧回读：代播版自身复检无坏帧、无未知区域。
        from app import apng

        recheck = apng.analyze(dl.content, f"{name}.standin")
        assert recheck.frame_count == frames
        rep = apng.build_report(recheck)
        assert rep["summary"]["damaged_frames"] == 0
        assert rep["summary"]["frames_with_unknown_display"] == 0


def test_standin_available_for_damaged_session_and_unknown_aid() -> None:
    r = client.post("/api/inspect/sample/damaged_restore.apng")
    aid = r.json()["analysis_id"]
    dl = client.get(f"/api/analysis/{aid}/standin.apng")
    assert dl.status_code == 200
    img = Image.open(io.BytesIO(dl.content))
    assert img.size == (320, 200)
    assert img.n_frames == 3
    # 帧 #0 完好，代播首帧保留其像素（左上角是渐变底色，不透明）。
    assert img.convert("RGBA").getpixel((5, 5))[3] == 255

    assert client.get("/api/analysis/nope/standin.apng").status_code == 404


def test_standin_cached_and_stable() -> None:
    r = client.post("/api/inspect/sample/normal.apng")
    aid = r.json()["analysis_id"]
    a = client.get(f"/api/analysis/{aid}/standin.apng").content
    b = client.get(f"/api/analysis/{aid}/standin.apng").content
    assert a == b
