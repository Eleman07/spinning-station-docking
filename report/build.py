"""Compile report.typ into a PDF. Run the scripts in gnc/ first."""
from pathlib import Path
import typst

here = Path(__file__).resolve().parent
typst.compile(here / "report.typ", output=here / "gnc_report.pdf",
              root=here.parent)
print("written", here / "gnc_report.pdf")
