"""This computer's own settings, never part of the program: a JSON file named by HEBREW_OCR_SETTINGS, or
.hebrew-ocr.json in your home folder.

    {"library": "<folder of Sefaria-export texts>", "private_names": ["names never shown in a volunteer package"]}
"""
import json
import os


def path() -> str:
    return os.environ.get("HEBREW_OCR_SETTINGS") or os.path.join(os.path.expanduser("~"), ".hebrew-ocr.json")


def read() -> dict:
    """The settings; {} when there is no file.  A file that cannot be read is an error, never taken as empty."""
    try:
        with open(path(), encoding="utf8") as f:
            return json.load(f)
    except FileNotFoundError:
        return {}
