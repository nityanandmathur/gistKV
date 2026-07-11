"""Load pinned-checkpoint metadata from PINS.json (FAIL LOUD if missing)."""
import json
import os

_PINS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "PINS.json")


def load_pins():
    with open(_PINS_PATH, "r") as f:
        return json.load(f)


def get_pin(name):
    pins = load_pins()
    if name not in pins:
        raise KeyError(f"No pin named {name!r} in PINS.json (have {sorted(pins)})")
    return pins[name]
