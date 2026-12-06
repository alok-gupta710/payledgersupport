"""Split .env into what Cloud Run needs, without ever printing a secret value.

    python deploy/cloudrun_env.py env      # writes deploy/env.cloudrun.yaml (non-secret settings only)
    python deploy/cloudrun_env.py secrets  # prints KEY names that have a value in .env (one per line)
    python deploy/cloudrun_env.py value KEY  # prints one value; used only to pipe it into Secret Manager

Secrets (API keys) go to Secret Manager, never into env.cloudrun.yaml, the image or the source upload.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECRET_KEYS = ["OPENAI_API_KEY", "PINECONE_API_KEY", "LANGSMITH_API_KEY"]
# Non-secret settings copied from .env when set. Paths are fixed below for the container, not taken from .env.
PASS_THROUGH = ["OPENAI_BASE_URL", "OPENAI_MODEL", "JUDGE_MODEL", "PINECONE_INDEX_NAME", "PINECONE_CLOUD",
                "PINECONE_REGION", "VECTOR_BACKEND", "EMBEDDING_MODEL", "RAG_CHUNKING", "RAG_SCORE_THRESHOLD",
                "HINT_THRESHOLD", "LANGSMITH_TRACING", "LANGSMITH_PROJECT", "PROMPT_VERSION", "REQUEST_TIMEOUT_S",
                "LLM_APP_RETRIES", "FEATURE_PLANNING", "FEATURE_MEMORY", "FEATURE_ADAPTATION", "FEATURE_SAFETY_GUARD"]
CLOUD_RUN = {  # always set on Cloud Run
    "APP_ENV": "prod",                       # fault injection refused
    "LOG_STDOUT_LEVEL": "INFO",              # stdout -> Cloud Logging is the durable log
    "LOG_DIR": "/tmp/logs",                  # per-instance scratch (Operations tab); not on the bucket
    "MEMORY_DIR": "/data/memory_store",      # durable: Cloud Storage volume
    "FEEDBACK_PATH": "/data/feedback/feedback.jsonl",
    "REGISTRY_PATH": "/data/adaptations/registry.json",
}


def load() -> dict:
    from dotenv import dotenv_values
    path = ROOT / ".env"
    if not path.exists():
        sys.exit("No .env found: cp .env.example .env and add your keys first.")
    return {k: (v or "").strip() for k, v in dotenv_values(path).items()}


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "env"
    env = load()
    if cmd == "secrets":
        print("\n".join(k for k in SECRET_KEYS if env.get(k)))
    elif cmd == "value":
        sys.stdout.write(env.get(sys.argv[2], ""))
    else:
        out = {k: env[k] for k in PASS_THROUGH if env.get(k)}
        out.update(CLOUD_RUN)
        if env.get("OPENAI_API_KEY"):
            out["DRY_RUN"] = "false"
        lines = [f'{k}: "{v}"' for k, v in out.items()]
        (ROOT / "deploy" / "env.cloudrun.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote deploy/env.cloudrun.yaml ({len(out)} settings, no secrets)")


if __name__ == "__main__":
    main()
