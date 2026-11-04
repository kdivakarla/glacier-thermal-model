import sys
from pathlib import Path

# Make the repo root importable so `import glacier_thermal` works without installing.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
