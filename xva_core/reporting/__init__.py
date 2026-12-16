"""In-memory desk reports. Each format checks the valuation and data origin."""

from .excel import excel_report
from .pdf import pdf_report

__all__ = ["excel_report", "pdf_report"]
