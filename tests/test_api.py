import importlib

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    import app.main

    importlib.reload(app.main)
    return TestClient(app.main.app)


def test_ask_before_upload_is_rejected(client):
    assert client.post("/ask", json={"question": "anything?"}).status_code == 409


def test_upload_and_ask_returns_right_page(client, handbook_pdf):
    r = client.post("/documents", files={"file": ("handbook.pdf", handbook_pdf, "application/pdf")})
    assert r.status_code == 201 and r.json()["chunks"] >= 2

    r = client.post("/ask", json={"question": "How many days of annual leave per year?"})
    body = r.json()
    assert r.status_code == 200
    assert body["sources"][0]["page"] == 1
    assert "24 days" in body["answer"]


def test_reupload_replaces_document(client, handbook_pdf):
    client.post("/documents", files={"file": ("handbook.pdf", handbook_pdf, "application/pdf")})
    r = client.post("/documents", files={"file": ("handbook.pdf", handbook_pdf, "application/pdf")})
    assert r.json()["replaced_chunks"] > 0
    assert len(client.get("/documents").json()["documents"]) == 1


def test_unrelated_question_is_not_answered(client, handbook_pdf):
    client.post("/documents", files={"file": ("handbook.pdf", handbook_pdf, "application/pdf")})
    r = client.post("/ask", json={"question": "quantum chromodynamics gluon"})
    assert r.json()["sources"] == []
    assert "could not find" in r.json()["answer"]


def test_non_pdf_rejected(client):
    r = client.post("/documents", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 400
