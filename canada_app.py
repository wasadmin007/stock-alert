"""Canadian TSX-focused Streamlit entry point."""

import os
from pathlib import Path
import runpy


os.environ.setdefault('STOCK_APP_DEFAULT_MARKET', 'Canada')
runpy.run_path(Path(__file__).with_name('app.py'), run_name='__main__')
