"""Exercise m29-e1: Settings from a TOML file

Programs read their settings from files, and TOML is the format Python itself uses: your
`pyproject.toml` is TOML. Write `load_settings(path)`, which reads a file like this

```toml
name = "notes"
port = 8080
debug = true
data_dir = "storage"
```

and returns a dictionary of settings.

1. Start from a copy of `DEFAULTS` and update it with the values from the file. Never change
   `DEFAULTS` itself.
2. Read the file with the standard library's `tomllib`, which wants the file opened in binary
   mode: `open(path, "rb")`. If the file doesn't exist, let the `FileNotFoundError` happen.
3. If the file has keys that aren't in `DEFAULTS`, raise `ValueError` with a message that
   names every unknown key, such as `unknown settings: colour, prot`.
4. `port` must be a whole number from 1 to 65535, and `debug` must be `true` or `false`.
   Otherwise raise `ValueError`. Careful: in Python `True` is also an `int`, so check for
   `bool` first.
5. Return `data_dir` as a `pathlib.Path`. A relative `data_dir` is relative to the folder
   the TOML file is in, not to the folder you ran the program from: `"storage"` in
   `projects/notes/config.toml` means `projects/notes/storage`. Absolute paths stay as they are.

Check your work:  uv run pfz check m29-e1
"""

from pathlib import Path

DEFAULTS = {"name": "app", "port": 8000, "debug": False, "data_dir": "data"}


def load_settings(path: str | Path) -> dict:
    raise NotImplementedError("write load_settings")
