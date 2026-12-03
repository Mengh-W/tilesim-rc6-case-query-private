"""CLI wrapper for ATK_CIDA golden-source roofline simulation."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))))

from core.frontend.adaptor.pytorch.golden_adapter import main


if __name__ == "__main__":
    raise SystemExit(main())
