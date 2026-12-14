"""Compare the final counterflow flame prediction with the reference profiles."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from shared.flame_evaluation import evaluate


if __name__ == "__main__":
    evaluate(HERE, "counterflow")
