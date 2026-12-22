from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import fitz
from fastapi.testclient import TestClient

from paper_scalpel.server import create_app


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


def test_server_endpoints_end_to_end(tmp_path: Path) -> None:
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
    assert len(sb["scenes"]) == 5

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
