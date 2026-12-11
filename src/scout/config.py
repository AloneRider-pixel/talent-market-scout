"""Runtime settings, all from environment variables (see .env.example)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

try:  # optional dependency: the repo runs without python-dotenv if the vars are exported
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover
    pass


@dataclass
class Settings:
    # model
    provider: str = field(default_factory=lambda: os.getenv("SCOUT_PROVIDER", "groq").lower())
    model: str = field(default_factory=lambda: os.getenv("SCOUT_MODEL", "openai/gpt-oss-120b"))
    temperature: float = field(default_factory=lambda: float(os.getenv("SCOUT_TEMPERATURE", "0")))
    # graph behaviour
    max_broaden_rounds: int = field(default_factory=lambda: int(os.getenv("SCOUT_MAX_BROADEN", "2")))
    max_tool_rounds: int = field(default_factory=lambda: int(os.getenv("SCOUT_MAX_TOOL_ROUNDS", "4")))
    batch_size: int = field(default_factory=lambda: int(os.getenv("SCOUT_BATCH_SIZE", "15")))
    review_plan: bool = field(default_factory=lambda: os.getenv("SCOUT_REVIEW_PLAN", "false").lower() == "true")
    user_id: str = field(default_factory=lambda: os.getenv("SCOUT_USER_ID", "default-user"))
    # jobs data
    providers: tuple[str, ...] = field(default_factory=lambda: _providers())


def _providers() -> tuple[str, ...]:
    """Providers that can run right now: workable always, adzuna only with keys."""
    wanted = [p.strip() for p in os.getenv("SCOUT_PROVIDERS", "workable,adzuna").split(",") if p.strip()]
    if "adzuna" in wanted and not (os.getenv("ADZUNA_APP_ID") and os.getenv("ADZUNA_APP_KEY")):
        wanted.remove("adzuna")
    return tuple(wanted)


def settings() -> Settings:
    return Settings()
