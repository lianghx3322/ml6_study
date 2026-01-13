import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DbConfig:
    dsn: str


def _load_env_file(path: Path) -> None:
    try:
        content = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'").strip('"')
        if not key:
            continue
        if key not in os.environ:
            os.environ[key] = value


def load_db_config() -> DbConfig:
    env_file = os.environ.get("POSTGRES_ENV_FILE")
    if env_file:
        _load_env_file(Path(env_file))
    else:
        default_env = Path(__file__).resolve().parents[1] / "jobs" / ".env"
        _load_env_file(default_env)

    dsn = os.environ.get("POSTGRES_DSN")
    if dsn:
        return DbConfig(dsn=dsn)

    host = os.environ.get("POSTGRES_HOST")
    port = os.environ.get("POSTGRES_PORT", "5432")
    user = os.environ.get("POSTGRES_USER")
    password = os.environ.get("POSTGRES_PASSWORD")
    dbname = os.environ.get("POSTGRES_DB")

    missing = [k for k, v in [
        ("POSTGRES_HOST", host),
        ("POSTGRES_USER", user),
        ("POSTGRES_PASSWORD", password),
        ("POSTGRES_DB", dbname),
    ] if not v]
    if missing:
        raise RuntimeError(f"Missing DB env vars: {', '.join(missing)} (or set POSTGRES_DSN)")

    return DbConfig(dsn=f"postgresql://{user}:{password}@{host}:{port}/{dbname}")
