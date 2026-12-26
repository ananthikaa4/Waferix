import os
import sys
import tempfile
from pathlib import Path

# Keep test data away from the real database. Must run before backend imports.
os.environ["WV_DATA_DIR"] = tempfile.mkdtemp(prefix="wv-test-")
os.environ.pop("DATABASE_URL", None)
os.environ["WV_QUEUE"] = "thread"
os.environ["WV_STORAGE"] = "local"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
