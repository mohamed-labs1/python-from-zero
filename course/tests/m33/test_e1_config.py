import dataclasses

import pytest

from pfz.testing import load

ex = load("m33.e1_config")
URL = "postgresql://app:s3cret@db:5432/notes"


def test_only_the_database_url_is_required():
    s = ex.Settings.from_env({"APP_DATABASE_URL": URL})
    assert s == ex.Settings(database_url=URL)
    assert (s.debug, s.port, s.allowed_hosts, s.log_level) == (False, 8000, ("localhost",), "INFO")


def test_every_setting_can_be_set():
    s = ex.Settings.from_env(
        {
            "APP_DATABASE_URL": URL,
            "APP_DEBUG": "Yes",
            "APP_PORT": "9000",
            "APP_ALLOWED_HOSTS": " example.com, ,api.example.com ,",
            "APP_LOG_LEVEL": "warning",
        }
    )
    assert s.debug is True and s.port == 9000
    assert s.allowed_hosts == ("example.com", "api.example.com")
    assert s.log_level == "WARNING"


@pytest.mark.parametrize(
    "word,value",
    [
        ("1", True),
        ("TRUE", True),
        ("on", True),
        ("yes", True),
        ("0", False),
        ("False", False),
        ("off", False),
        ("NO", False),
    ],
)
def test_debug_words(word, value):
    assert ex.Settings.from_env({"APP_DATABASE_URL": URL, "APP_DEBUG": word}).debug is value


def test_variables_without_the_prefix_are_ignored():
    s = ex.Settings.from_env({"APP_DATABASE_URL": URL, "PORT": "1", "DEBUG": "true"})
    assert s.port == 8000 and s.debug is False


def test_another_prefix():
    s = ex.Settings.from_env(
        {"NOTES_DATABASE_URL": URL, "NOTES_PORT": "81", "APP_PORT": "82"}, prefix="NOTES_"
    )
    assert s.port == 81


def test_reads_os_environ_by_default(monkeypatch):
    monkeypatch.setenv("APP_DATABASE_URL", "sqlite:///notes.db")
    monkeypatch.setenv("APP_PORT", "8123")
    s = ex.Settings.from_env()
    assert s.database_url == "sqlite:///notes.db" and s.port == 8123


def test_a_missing_database_url_is_a_problem():
    with pytest.raises(ex.ConfigError) as e:
        ex.Settings.from_env({})
    assert len(e.value.problems) == 1 and e.value.problems[0].startswith("APP_DATABASE_URL")


def test_every_problem_is_reported_at_once():
    with pytest.raises(ex.ConfigError) as e:
        ex.Settings.from_env({"APP_DEBUG": "maybe", "APP_PORT": "eighty", "APP_LOG_LEVEL": "loud"})
    problems = e.value.problems
    assert len(problems) == 4, problems
    for name in ["APP_DATABASE_URL", "APP_DEBUG", "APP_PORT", "APP_LOG_LEVEL"]:
        assert any(p.startswith(name) for p in problems), f"no problem reported for {name}"


@pytest.mark.parametrize("port", ["0", "65536", "-5", "80.5", ""])
def test_bad_ports(port):
    with pytest.raises(ex.ConfigError):
        ex.Settings.from_env({"APP_DATABASE_URL": URL, "APP_PORT": port})


def test_settings_cannot_be_changed_after_they_are_made():
    s = ex.Settings.from_env({"APP_DATABASE_URL": URL})
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.port = 1


@pytest.mark.parametrize(
    "url,safe",
    [
        (URL, "postgresql://app:***@db:5432/notes"),
        (
            "postgresql+psycopg://user:p%40ss@localhost/db",
            "postgresql+psycopg://user:***@localhost/db",
        ),
        ("sqlite:///./notes.db", "sqlite:///./notes.db"),
        ("postgresql://app@db/notes", "postgresql://app@db/notes"),
    ],
)
def test_safe_url_hides_the_password(url, safe):
    assert ex.Settings(database_url=url).safe_url() == safe


def test_repr_does_not_show_the_password():
    text = repr(ex.Settings(database_url=URL))
    assert "s3cret" not in text and "Settings(" in text
