"""
Legacy local entry — Streamlit Cloud uses streamlit_app.py.

  streamlit run streamlit_app.py
"""

from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().parent / "streamlit_app.py"), run_name="__main__")
