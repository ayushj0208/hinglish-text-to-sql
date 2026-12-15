"""web/test/fixtures.json must match what the Python code produces now,
so the browser tests compare against the current behaviour."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIXTURES = ROOT / "web" / "test" / "fixtures.json"


def test_web_fixtures_are_current(tmp_path):
    before = FIXTURES.read_text(encoding="utf-8")
    try:
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_web_fixtures.py")], check=True, capture_output=True)
        after = FIXTURES.read_text(encoding="utf-8")
    finally:
        FIXTURES.write_text(before, encoding="utf-8")
    assert json.loads(before) == json.loads(after), "run: python3 scripts/make_web_fixtures.py"
