"""Run the tests without pytest: python tests/run_tests.py (pytest also works if installed)."""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import test_pipeline  # noqa: E402

names = [name for name in dir(test_pipeline) if name.startswith("test_")]
failed = 0
for name in names:
    try:
        getattr(test_pipeline, name)()
        print("PASS", name)
    except Exception:  # noqa: BLE001 - report every failing test
        failed += 1
        print("FAIL", name)
        traceback.print_exc()
print(f"{len(names) - failed}/{len(names)} passed")
sys.exit(1 if failed else 0)
