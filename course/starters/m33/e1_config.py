"""Exercise m33-e1: Typed settings from the environment

The standard way to configure a service is with environment variables: the same code, and
the same Docker image, runs on your laptop, in CI and in production, and only the variables
change. Secrets such as passwords never go into your code or into git.

Write `Settings.from_env(env=None, prefix="APP_")`, which builds a `Settings` from variables
like `APP_DATABASE_URL` and `APP_PORT`, reading `os.environ` when `env` is `None`:

| Variable | Field | Rules |
|---|---|---|
| APP_DATABASE_URL | database_url | required |
| APP_DEBUG | debug | true/false, yes/no, on/off or 1/0, in any case; default False |
| APP_PORT | port | a whole number from 1 to 65535; default 8000 |
| APP_ALLOWED_HOSTS | allowed_hosts | separated by commas, spaces trimmed, empty parts dropped, as a tuple; default ("localhost",) |
| APP_LOG_LEVEL | log_level | DEBUG, INFO, WARNING or ERROR, in any case, stored in capitals; default "INFO" |

1. Only variables with the prefix count: `PORT=1` changes nothing. With `prefix="NOTES_"`
   the variables are `NOTES_DATABASE_URL` and so on.
2. Don't stop at the first mistake. Collect every problem and raise one `ConfigError` whose
   `problems` list has one message per bad variable, each starting with the variable's full
   name, so whoever deploys the service can fix everything in one go.
3. `safe_url()` returns `database_url` with any password replaced by `***`, for logging:
   `postgresql://app:secret@db:5432/notes` becomes `postgresql://app:***@db:5432/notes`.
   `urllib.parse.urlsplit` splits a URL into its parts.
4. `repr(settings)` must not show the password either: tracebacks and debug logs print
   objects, and that's how secrets leak.

Check your work:  uv run pfz check m33-e1
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR")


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
        raise NotImplementedError("write from_env")

    def safe_url(self) -> str:
        raise NotImplementedError("write safe_url")
