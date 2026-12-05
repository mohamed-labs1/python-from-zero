from pathlib import Path

import pytest

from pfz.testing import load

ex = load("m29.e1_settings")


def write(tmp_path: Path, text: str, name: str = "config.toml") -> Path:
    p = tmp_path / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


def test_an_empty_file_gives_the_defaults(tmp_path):
    s = ex.load_settings(write(tmp_path, ""))
    assert (s["name"], s["port"], s["debug"]) == ("app", 8000, False)


def test_values_in_the_file_replace_the_defaults(tmp_path):
    s = ex.load_settings(write(tmp_path, 'name = "notes"\nport = 8080\ndebug = true\n'))
    assert (s["name"], s["port"], s["debug"]) == ("notes", 8080, True)


def test_the_path_can_be_a_string(tmp_path):
    assert ex.load_settings(str(write(tmp_path, "port = 9000")))["port"] == 9000


def test_defaults_are_never_changed(tmp_path):
    before = dict(ex.DEFAULTS)
    ex.load_settings(write(tmp_path, 'name = "changed"\nport = 1234\ndata_dir = "x"'))
    assert before == ex.DEFAULTS


def test_data_dir_is_relative_to_the_config_file(tmp_path):
    s = ex.load_settings(write(tmp_path, 'data_dir = "storage"', name="proj/config.toml"))
    assert isinstance(s["data_dir"], Path), "data_dir should be a pathlib.Path"
    assert s["data_dir"].resolve() == (tmp_path / "proj" / "storage").resolve()


def test_the_default_data_dir_is_next_to_the_config_file(tmp_path):
    s = ex.load_settings(write(tmp_path, "", name="proj/config.toml"))
    assert Path(s["data_dir"]).resolve() == (tmp_path / "proj" / "data").resolve()


def test_an_absolute_data_dir_is_kept(tmp_path):
    target = (tmp_path / "elsewhere").resolve()
    s = ex.load_settings(
        write(tmp_path, f"data_dir = '{target.as_posix()}'", name="proj/config.toml")
    )
    assert Path(s["data_dir"]).resolve() == target


def test_unknown_keys_are_all_named_in_the_error(tmp_path):
    with pytest.raises(ValueError) as e:
        ex.load_settings(write(tmp_path, 'prot = 80\ncolour = "red"\nport = 80'))
    assert "prot" in str(e.value) and "colour" in str(e.value)


@pytest.mark.parametrize("value", ['"8000"', "8000.0", "0", "70000", "-1", "true"])
def test_bad_ports_are_rejected(tmp_path, value):
    with pytest.raises(ValueError):
        ex.load_settings(write(tmp_path, f"port = {value}"))


def test_debug_must_be_true_or_false(tmp_path):
    with pytest.raises(ValueError):
        ex.load_settings(write(tmp_path, 'debug = "yes"'))


def test_a_missing_file_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        ex.load_settings(tmp_path / "missing.toml")
