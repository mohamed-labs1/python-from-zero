"""Reference solution for m33-e1: Typed settings from the environment."""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")
TRUE, FALSE = {"1", "true", "yes", "on"}, {"0", "false", "no", "off"}


class ConfigError(Exception):
    def __init__(self, problems: list[str]) -> None:
        super().__init__("bad configuration:\n" + "\n".join(f"  - {p}" for p in problems))
        self.problems = list(problems)


@dataclass(frozen=True)
class Settings:
    database_url: str
    debug: bool = False
    port: int = 8000
    allowed_hosts: tuple[str, ...] = ("localhost",)
    log_level: str = "INFO"

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None, prefix: str = "APP_") -> "Settings":
        env = os.environ if env is None else env
        values: dict = {}
        problems: list[str] = []

        url = env.get(prefix + "DATABASE_URL", "").strip()
        if url:
            values["database_url"] = url
        else:
            problems.append(f"{prefix}DATABASE_URL is required")

        if (raw := env.get(prefix + "DEBUG")) is not None:
            word = raw.strip().lower()
            if word in TRUE or word in FALSE:
                values["debug"] = word in TRUE
            else:
                problems.append(f"{prefix}DEBUG must be true or false, not {raw!r}")

        if (raw := env.get(prefix + "PORT")) is not None:
            try:
                port = int(raw)
            except ValueError:
                port = 0
            if 1 <= port <= 65535:
                values["port"] = port
            else:
                problems.append(f"{prefix}PORT must be a whole number from 1 to 65535, not {raw!r}")

        if (raw := env.get(prefix + "ALLOWED_HOSTS")) is not None:
            values["allowed_hosts"] = tuple(h.strip() for h in raw.split(",") if h.strip())

        if (raw := env.get(prefix + "LOG_LEVEL")) is not None:
            if raw.strip().upper() in LOG_LEVELS:
                values["log_level"] = raw.strip().upper()
            else:
                problems.append(
                    f"{prefix}LOG_LEVEL must be one of {', '.join(LOG_LEVELS)}, not {raw!r}"
                )

        if problems:
            raise ConfigError(problems)
        return cls(**values)

    def safe_url(self) -> str:
        parts = urlsplit(self.database_url)
        userinfo, at, hostport = parts.netloc.rpartition("@")
        if not at or ":" not in userinfo:
            return self.database_url  # no password to hide
        user = userinfo.split(":", 1)[0]
        return urlunsplit(parts._replace(netloc=f"{user}:***@{hostport}"))

    def __repr__(self) -> str:
        return (
            f"Settings(database_url={self.safe_url()!r}, debug={self.debug}, port={self.port}, "
            f"allowed_hosts={self.allowed_hosts}, log_level={self.log_level!r})"
        )
