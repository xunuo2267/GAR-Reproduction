"""Approved CCS five-learning-rate batch; separate from untouched author code."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ccs_batch import main

if __name__ == '__main__':
    main()
