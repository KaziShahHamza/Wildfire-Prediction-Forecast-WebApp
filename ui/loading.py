"""
California Wildfire Forecast — centered spinning ember loading indicator.

Provides a reusable context manager (`wildfire_loader`) that renders a
centered, pure-CSS spinning ember loader (no text) inside an `st.empty()`
placeholder while live weather/MODIS/FIRMS data loads, then clears cleanly.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import streamlit as st

# Pure-CSS centered dual-ring ember spinner (DOMPurify-safe, no text)
_SPINNER_HTML = """
<style>
@keyframes wfSpin {
  0% { transform: rotate(0deg); }
  100% { transform: rotate(360deg); }
}
@keyframes wfSpinRev {
  0% { transform: rotate(360deg); }
  100% { transform: rotate(0deg); }
}
.wf-spinner-center {
  display: flex;
  justify-content: center;
  align-items: center;
  padding: 48px 0;
  width: 100%;
}
.wf-spinner-ring {
  position: relative;
  width: 48px;
  height: 48px;
  border-radius: 50%;
  border: 4px solid rgba(234, 88, 12, 0.16);
  border-top-color: #ea580c;
  border-right-color: #f59e0b;
  animation: wfSpin 0.85s linear infinite;
}
.wf-spinner-ring::after {
  content: "";
  position: absolute;
  inset: 7px;
  border-radius: 50%;
  border: 3px solid rgba(220, 38, 38, 0.14);
  border-bottom-color: #dc2626;
  animation: wfSpinRev 1.15s linear infinite;
}
</style>
<div class="wf-spinner-center" role="status" aria-label="Loading wildfire forecast data">
  <div class="wf-spinner-ring"></div>
</div>
"""


# Context manager displaying the centered spinning loader while work runs
@contextmanager
def wildfire_loader(_message: str = "") -> Iterator[None]:
    """Show a centered spinning ember loader, then remove it when done."""
    slot = st.empty()
    slot.html(_SPINNER_HTML)
    try:
        yield
    finally:
        slot.empty()
