"""Prepare one day from an explicit CSV path. Usage: run_prepare_once.py DAY CSV_PATH"""

import sys
from pathlib import Path

from aisvtc.config import load_class_map, load_params, real_paths
from aisvtc.prepare import prepare_day

day, csv = sys.argv[1], Path(sys.argv[2])
print(prepare_day(day, csv, load_params(), load_class_map(), real_paths()))
