"""Tests run fully offline: DRY_RUN, keyword embeddings, in-memory vectors, temp folders for every store."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["DRY_RUN"] = "true"
os.environ["OPENAI_API_KEY"] = ""
os.environ["PINECONE_API_KEY"] = ""
os.environ["LANGSMITH_TRACING"] = "false"


@pytest.fixture()
def tmp_cfg(tmp_path, monkeypatch):
    import config
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("MEMORY_DIR", str(tmp_path / "memory"))
    monkeypatch.setenv("FEEDBACK_PATH", str(tmp_path / "feedback" / "f.jsonl"))
    monkeypatch.setenv("REGISTRY_PATH", str(tmp_path / "adaptations" / "registry.json"))
    monkeypatch.setenv("RETRY_BASE_S", "0.01")
    cfg = config.load_config()
    return cfg


@pytest.fixture()
def svc(tmp_cfg):
    import scenarios
    import service
    s = service.SupportService(tmp_cfg, model_factory=scenarios.scripted_factory())
    yield s
    s.shutdown()
