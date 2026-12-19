"""Keep the desktop controller, terminal client and notebooks on the same state."""
import os
from pathlib import Path


def result_path(directory):
    path = directory / "relay_result.json"
    return path if path.is_file() else directory / "se315_result.json"


def state_dir():
    override = os.getenv("RELAY_STATE_DIR") or os.getenv("SE315_STATE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if os.name == "nt":
        base = Path(os.getenv("LOCALAPPDATA", Path.home()))
        current, previous = base / "Relay", base / "SE315"
    else:
        base = Path(os.getenv("XDG_DATA_HOME", Path.home() / ".local/share"))
        current, previous = base / "relay", base / "se315"
    # Installation alone creates releases/ before the first controller launch.
    markers = ("setup.json", "preferences.json", "reports.json", "project-queue.json", "last-screen.json")
    for directory in (current, previous):
        if any((directory / name).is_file() for name in markers):
            return directory
    return current
