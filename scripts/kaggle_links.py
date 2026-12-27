import subprocess
import sys
from pathlib import Path

INPUT = Path("/kaggle/input/pmc")
OUTPUT = Path("/kaggle/working/structures")
SCORER = Path(__file__).with_name("score_relations.py")

if __name__ == "__main__":
    subprocess.run([sys.executable, "-m", "pip", "install", "docling"], check=True)
    subprocess.run([
        sys.executable, str(SCORER), "structures", "--tool", "docling", "--workers", "1",
        "--split", "hidden", "--pdfs", str(INPUT), "--out", str(OUTPUT),
    ], check=True)
