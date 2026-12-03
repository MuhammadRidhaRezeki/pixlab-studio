from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.app import ImageProcessingLabApp


def main() -> None:
    app = ImageProcessingLabApp()
    app.mainloop()


if __name__ == "__main__":
    main()
