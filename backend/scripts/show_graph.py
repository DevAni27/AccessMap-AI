"""
Print the LangGraph of the assessment pipeline as a Mermaid diagram (for the
report / slides; paste it into https://mermaid.live to get a picture).

    python scripts/show_graph.py
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.assessment import get_graph

OUT = Path(__file__).resolve().parents[1] / "data" / "pipeline_graph.mmd"

text = get_graph().get_graph().draw_mermaid()
OUT.write_text(text, encoding="utf-8")
print(text)
print(f"Written to {OUT}")
