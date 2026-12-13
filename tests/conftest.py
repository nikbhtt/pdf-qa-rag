import io

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def make_pdf(pages: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    for text in pages:
        y = 800
        for line in text.split("\n"):
            c.drawString(40, y, line)
            y -= 16
        c.showPage()
    c.save()
    return buf.getvalue()


@pytest.fixture
def handbook_pdf() -> bytes:
    return make_pdf([
        "Employee Handbook.\nAnnual leave is 24 days per year.\nUnused leave can be carried over up to 5 days.",
        "Expenses.\nTravel expenses must be submitted within 30 days.\nReceipts are required for amounts above 25 dollars.",
    ])
