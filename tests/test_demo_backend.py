"""Integration tests for the OpenGOP FastAPI demo backend, WASM serving & COOP/COEP headers."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import demo.backend.app as app_mod  # noqa: E402

client = TestClient(app_mod.app)


def test_health_and_coop_coep_headers():
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.headers.get("cross-origin-opener-policy") == "same-origin"
    assert resp.headers.get("cross-origin-embedder-policy") == "require-corp"
    body = resp.json()
    assert body["status"] in ("ready", "no_model")
    assert body["license"] == "Apache-2.0"


def test_drills_and_g2p_endpoints():
    r_drills = client.get("/api/drills")
    assert r_drills.status_code == 200
    cats = r_drills.json()["categories"]
    assert "vietnamese_pitfalls" in cats
    assert "minimal_pairs" in cats
    assert len(cats["vietnamese_pitfalls"][0]["words"]) >= 5

    r_g2p = client.get("/api/g2p", params={"text": "One clear word can change the world."})
    assert r_g2p.status_code == 200
    words = r_g2p.json()["words"]
    assert [w["text"] for w in words] == ["One", "clear", "word", "can", "change", "the", "world"]
    assert "l" in words[-1]["ipa"]


def test_wasm_hf_repo_resolution_symlinks_corp_and_traversal_blocking(tmp_path: Path, monkeypatch):
    """Verify OPENGOP_WASM_HF_REPO works with HF cache symlinks, sets CORP, and blocks traversal."""
    # Simulate Hugging Face Hub cache layout: snapshots/<rev>/<file> -> ../../blobs/<sha>
    blobs_dir = tmp_path / "blobs"
    snap_dir = tmp_path / "snapshots" / "abc123"
    blobs_dir.mkdir(parents=True)
    snap_dir.mkdir(parents=True)

    enc_blob = blobs_dir / "enc_sha"
    enc_blob.write_bytes(b"fake-onnx-encoder")
    cfg_blob = blobs_dir / "cfg_sha"
    cfg_blob.write_text(json.dumps({"model_name": "opengop-distilhubert-int8"}), encoding="utf-8")
    tier1_blob = blobs_dir / "tier1_sha"
    tier1_blob.write_text("{}", encoding="utf-8")

    (snap_dir / "encoder_ctc_superb_int8.onnx").symlink_to(enc_blob)
    (snap_dir / "model_config.json").symlink_to(cfg_blob)
    (snap_dir / "tier1_utterance_head.json").symlink_to(tier1_blob)

    monkeypatch.setattr(app_mod, "WASM_MODEL_DIR", tmp_path / "nonexistent_local_models")
    monkeypatch.setattr(app_mod, "wasm_model_dir", None)
    monkeypatch.setattr(app_mod, "wasm_load_error", None)
    monkeypatch.delenv("OPENGOP_WASM_MODEL_DIR", raising=False)
    monkeypatch.setenv("OPENGOP_WASM_HF_REPO", "example-org/opengop-distilhubert-int8")

    with patch("huggingface_hub.snapshot_download", return_value=str(snap_dir)) as mock_dl:
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["wasm_bundle_ready"] is True
        assert h["wasm_model_base_url"] == "/models/distilhubert"
        mock_dl.assert_called_once()
        _, kwargs = mock_dl.call_args
        assert kwargs["repo_id"] == "example-org/opengop-distilhubert-int8"
        assert set(kwargs["allow_patterns"]) == set(app_mod.ALLOWED_WASM_FILES)

        # Allowlisted JSON & ONNX artifacts succeed with CORP same-origin header
        r_cfg = client.get("/models/distilhubert/model_config.json")
        assert r_cfg.status_code == 200
        assert r_cfg.headers.get("cross-origin-resource-policy") == "same-origin"
        assert r_cfg.json()["model_name"] == "opengop-distilhubert-int8"

        r_enc = client.get("/models/distilhubert/encoder_ctc_superb_int8.onnx")
        assert r_enc.status_code == 200
        assert r_enc.headers.get("cross-origin-resource-policy") == "same-origin"
        assert r_enc.content == b"fake-onnx-encoder"

        # Non-allowlisted files (e.g., 44MB tier1 head) & traversal attempts MUST return 404
        assert client.get("/models/distilhubert/tier1_utterance_head.json").status_code == 404
        assert client.get("/models/distilhubert/..%2F..%2Fpyproject.toml").status_code == 404
        assert client.get("/models/distilhubert/subdir/model_config.json").status_code == 404
