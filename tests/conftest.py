import os
import sys
import tempfile
from pathlib import Path

# Keep test data away from the real database. Must run before backend imports.
os.environ["WX_DATA_DIR"] = tempfile.mkdtemp(prefix="waferix-test-")
os.environ.pop("DATABASE_URL", None)
os.environ["WX_QUEUE"] = "thread"
os.environ["WX_STORAGE"] = "local"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
