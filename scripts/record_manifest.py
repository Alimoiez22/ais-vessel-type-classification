"""Record the zips used on this machine in data/manifest.json. Usage: record_manifest.py DAY ZIP [NOTE]"""

import sys
from pathlib import Path

from aisvtc.download import URL_PATTERN, record_zip

day, zip_path = sys.argv[1], Path(sys.argv[2])
note = sys.argv[3] if len(sys.argv) > 3 else ""
print(record_zip(day, zip_path, URL_PATTERN.format(day=day), note))
