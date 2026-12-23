"""Gemeinsame Pfade: der Wurzelordner steht auf dem Suchpfad; BLAS auf einen Thread (kleine Gleichungssysteme)."""

import os
import sys
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: rechnet länger (Gegenläufe des Kerns, alle Beispiele und Regler der Oberfläche); CI lässt alle laufen")
