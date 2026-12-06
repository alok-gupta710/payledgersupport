"""Cloud Run deployment helpers: secrets must never reach the env file, the image or the source upload."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_env_file_for_cloud_run_holds_no_secrets(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location("cloudrun_env", ROOT / "deploy" / "cloudrun_env.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    (tmp_path / "deploy").mkdir()
    (tmp_path / ".env").write_text("OPENAI_API_KEY=sk-test-SECRET1\nPINECONE_API_KEY=pc-SECRET2\n"
                                   "OPENAI_BASE_URL=https://proxy.example/v1   # lab proxy\nLOG_DIR=./logs\n")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["cloudrun_env.py", "env"])
    mod.main()
    text = (tmp_path / "deploy" / "env.cloudrun.yaml").read_text()
    assert "SECRET" not in text
    assert 'OPENAI_BASE_URL: "https://proxy.example/v1"' in text      # inline comment stripped
    assert 'LOG_DIR: "/tmp/logs"' in text and 'MEMORY_DIR: "/data/memory_store"' in text


def test_env_is_never_uploaded_or_baked_into_the_image():
    for name in (".gcloudignore", ".dockerignore"):
        lines = (ROOT / name).read_text().splitlines()
        assert ".env" in lines, name
        assert "deploy/env.cloudrun.yaml" in lines, name


def test_deploy_scripts_parse():
    assert subprocess.run(["bash", "-n", str(ROOT / "deploy" / "cloud_run_deploy.sh")]).returncode == 0
    assert subprocess.run(["sh", "-n", str(ROOT / "docker-entrypoint.sh")]).returncode == 0
