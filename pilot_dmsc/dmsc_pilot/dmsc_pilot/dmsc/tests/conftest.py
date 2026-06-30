import sys
from pathlib import Path

# Make `import src.*` work in tests without installing the package.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
