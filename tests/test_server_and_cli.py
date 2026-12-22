from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import fitz
import pytest
from fastapi.testclient import TestClient

from paper_scalpel.cli import resolve_api_key
from paper_scalpel.llm_engine import ProviderMode
from paper_scalpel.models import ParsedPaper
from paper_scalpel.server import JobManager, create_app
from paper_scalpel.storage import WorkspaceStore


def _make_pdf_bytes(title: str = "Test Paper: Fast Sparse Routing") -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), title, fontsize=16)
    page.insert_textbox(
        fitz.Rect(72, 110, 520, 740),
        (
            "Abstract\nWe propose sparse routing.\n\n"
            "1. Introduction\nDense attention is slow.\n\n"
            "2. Methodology\nWe prune tokens.\n\n"
            "3. Experiments\nMMLU improves to 78.4.\n"
        ),
        fontsize=11,
    )
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_server_endpoints_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The built frontend is not in git, so stand in for it.
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("<title>Paper Scalpel</title>")
    monkeypatch.setattr("paper_scalpel.server._STATIC_DIR", static)
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/api/doctor").status_code == 200
    providers = client.get("/api/providers").json()
    assert len(providers) >= 10

    # Reject non-PDF
    bad = client.post(
        "/api/papers/upload",
        files={"file": ("not.pdf", b"hello", "application/pdf")},
    )
    assert bad.status_code == 400

    # Upload valid PDF
    pdf_bytes = _make_pdf_bytes()
    up = client.post(
        "/api/papers/upload",
        files={"file": ("paper.pdf", pdf_bytes, "application/pdf")},
        data={"strip_references": "true"},
    )
    assert up.status_code == 200
    paper_data = up.json()
    pid = paper_data["paper_id"]

    assert client.get(f"/api/papers/{pid}").status_code == 200
    assert client.get(f"/api/papers/{pid}/pdf").status_code == 200
    assert client.get(f"/api/papers/{pid}/benchmarks").status_code == 200

    # Mocked SSE analysis stream
    with patch(
        "paper_scalpel.server.HybridLLMEngine.stream_completion",
        return_value=iter(["Summary delta [Sec. 1]."]),
    ):
        res = client.post(
            f"/api/papers/{pid}/analyze/executive_summary",
            json={"llm": {"model_name": "qwen2.5:7b-instruct"}},
        )
        assert res.status_code == 200
        assert "Summary delta [Sec. 1]." in res.text
        assert "event: verification" in res.text

    # Export endpoints
    md_exp = client.get(f"/api/papers/{pid}/export/md")
    assert md_exp.status_code == 200
    assert "Summary delta [Sec. 1]." in md_exp.text
    assert client.get(f"/api/papers/{pid}/export/json").status_code == 200

    # Heuristic storyboard generation + PUT update
    sb_res = client.post(
        f"/api/papers/{pid}/video/storyboard",
        json={"use_llm": False, "target_duration_sec": 90, "style_preset": "3b1b_dark"},
    )
    assert sb_res.status_code == 200
    sb = sb_res.json()
    assert sb["scenes"][0]["beat_type"] == "hook"

    # Honest 502 when AI Storyboard Director fails (never silently swapped)
    with patch(
        "paper_scalpel.server.StoryboardDirector.generate_storyboard",
        side_effect=RuntimeError("model 'missing:latest' not found"),
    ):
        fail_res = client.post(
            f"/api/papers/{pid}/video/storyboard",
            json={"use_llm": True, "target_duration_sec": 90, "style_preset": "arxiv_obsidian"},
        )
        assert fail_res.status_code == 502
        assert "AI Storyboard Director failed" in fail_res.json()["detail"]

    sb["scenes"][0]["title"] = "Edited Title"
    put_res = client.put(f"/api/papers/{pid}/video/storyboard", json=sb)
    assert put_res.status_code == 200
    assert put_res.json()["scenes"][0]["title"] == "Edited Title"

    # Chat SSE + Compare SSE
    with patch(
        "paper_scalpel.server.HybridLLMEngine.stream_completion",
        return_value=iter(["Grounded chat [Sec. 1]."]),
    ):
        chat_res = client.post(
            f"/api/papers/{pid}/chat",
            json={"question": "What does sparse routing do?", "llm": {"model_name": "qwen2.5:7b-instruct"}},
        )
        assert chat_res.status_code == 200
        assert "event: sources" in chat_res.text
        assert "Grounded chat [Sec. 1]." in chat_res.text

    # Built Studio SPA served on /
    spa_res = client.get("/")
    assert spa_res.status_code == 200
    assert "Paper Scalpel" in spa_res.text


def test_cli_doctor_and_help() -> None:
    res = subprocess.run(
        [sys.executable, "-m", "paper_scalpel.cli", "doctor"],
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    assert "Paper Scalpel 2.0" in res.stdout


def test_environment_keys_only_go_to_the_official_address(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "env-key")
    monkeypatch.setenv("LLM_API_KEY", "fallback-key")
    openai = ProviderMode.CLOUD_OPENAI
    assert resolve_api_key(openai, "", "https://api.openai.com/v1") == "env-key"
    for url in (
        "https://evil.example/v1",
        "http://api.openai.com/v1",
        "https://api.openai.com.evil.example/v1",
        "https://api.openai.com@evil.example/v1",
        "https://api.openai.com:8443/v1",
    ):
        assert resolve_api_key(openai, "", url) == ""
        assert resolve_api_key(openai, "typed", url) == "typed"
    assert resolve_api_key(ProviderMode.CUSTOM_ENDPOINT, "", "https://evil.example/v1") == ""


def _store_with_job(tmp_path: Path) -> WorkspaceStore:
    store = WorkspaceStore(data_dir=tmp_path)
    store.save_paper(ParsedPaper("T", "A", 1, "text", "text"), content_hash="a" * 64)
    store.create_render_job("job", str(store.list_papers()[0]["paper_id"]))
    return store


def test_job_finishing_while_a_page_connects_still_ends_the_stream(tmp_path: Path) -> None:
    store = _store_with_job(tmp_path)
    jobs = JobManager(store)
    store.update_render_job("job", status="running")
    real_get = store.get_render_job
    finisher: list[threading.Thread] = []

    def finish() -> None:
        jobs._record("job", [], {"step": "last"})
        store.update_render_job("job", status="completed")
        jobs._publish("job", None)

    def get_then_finish(job_id: str) -> dict[str, object] | None:
        job = real_get(job_id)
        if not finisher:  # the job completes right after the page has read "running"
            finisher.append(threading.Thread(target=finish))
            finisher[0].start()
            finisher[0].join(timeout=0.3)
        return job

    with patch.object(store, "get_render_job", get_then_finish):
        q = jobs.subscribe("job")
    assert q.get(timeout=3) == {"step": "last"}
    assert q.get(timeout=3) is None


def test_jobs_left_open_by_a_stopped_server_are_marked_failed(tmp_path: Path) -> None:
    store = _store_with_job(tmp_path)
    store.update_render_job("job", status="running")
    jobs = JobManager(store)
    assert jobs.subscribe("job").get(timeout=1) is None
    assert store.get_render_job("job")["status"] == "failed"  # type: ignore[index]


def test_page_images_and_citation_lookup(tmp_path: Path) -> None:
    doc = fitz.open()
    page = doc.new_page()
    lines = ["1 Introduction", "Some text here.", "2 Method", "Table 1: Scores", "2.1 Details", "3 Results", "4 Conclusion"]
    for i, line in enumerate(lines):
        page.insert_text((72, 100 + 40 * i), line)
    client = TestClient(create_app(data_dir=tmp_path / "ws"))
    pid = client.post(
        "/api/papers/upload", files={"file": ("p.pdf", doc.tobytes(), "application/pdf")}
    ).json()["paper_id"]

    # An attachment would download instead of opening in the browser
    assert client.get(f"/api/papers/{pid}/pdf").headers["content-disposition"].startswith("inline")
    assert len(client.get(f"/api/papers/{pid}/pages").json()) == 1
    image = client.get(f"/api/papers/{pid}/pages/1?width=300")
    assert image.headers["content-type"] == "image/png" and image.content.startswith(b"\x89PNG")
    assert client.get(f"/api/papers/{pid}/pages/9").status_code == 404

    def locate(kind: str, ref: str) -> dict:
        return client.get(f"/api/papers/{pid}/locate", params={"kind": kind, "ref": ref}).json()

    section, table = locate("section", "2.1"), locate("table", "1")
    assert section["page"] == table["page"] == 1
    assert table["box"][1] < section["box"][1]
    assert locate("section", "9.4") == {"page": None}
    assert locate("table", "7") == {"page": None}
