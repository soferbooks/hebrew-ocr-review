"""The tests never read this computer's own settings or library (reading a whole library takes minutes)."""
import json
import os
import tempfile

_d = tempfile.mkdtemp(prefix="hebrew_ocr_tests_")
with open(os.path.join(_d, "settings.json"), "w", encoding="utf8") as _f:
    json.dump({"library": os.path.join(_d, "library"), "private_names": ["secretlib", "private-scans"]}, _f)
os.environ["HEBREW_OCR_SETTINGS"] = os.path.join(_d, "settings.json")
os.environ.pop("HEBREW_OCR_LIBRARY", None)
