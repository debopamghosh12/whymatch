"""Run migrations from the repo root: python scripts/migrate.py [--dsn DSN]"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.migrate import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
