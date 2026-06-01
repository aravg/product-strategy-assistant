import io
from datetime import datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    HRFlowable, PageBreak,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY


BRAND_DARK = colors.HexColor("#1a1a2e")
BRAND_BLUE = colors.HexColor("#4f46e5")
BRAND_ACCENT = colors.HexColor("#7c3aed")
BRAND_LIGHT = colors.HexColor("#e0e7ff")
BRAND_GRAY = colors.HexColor("#64748b")
WHITE = colors.white


def _make_styles():
    base = getSampleStyleSheet()

    title = ParagraphStyle(
        "ReportTitle",
        parent=base["Title"],
        fontSize=28,
        textColor=WHITE,
        alignment=TA_CENTER,
        spaceAfter=6,
        fontName="Helvetica-Bold",
    )
    subtitle = ParagraphStyle(
        "ReportSubtitle",
        parent=base["Normal"],
        fontSize=12,
        textColor=BRAND_LIGHT,
        alignment=TA_CENTER,
        spaceAfter=4,
        fontName="Helvetica",
    )
    section = ParagraphStyle(
        "SectionHeader",
        parent=base["Heading1"],
        fontSize=16,
        textColor=BRAND_BLUE,
        spaceBefore=16,
        spaceAfter=8,
        fontName="Helvetica-Bold",
        borderPad=4,
    )
    subsection = ParagraphStyle(
        "SubSection",
        parent=base["Heading2"],
        fontSize=13,
        textColor=BRAND_DARK,
        spaceBefore=10,
        spaceAfter=4,
        fontName="Helvetica-Bold",
    )
    body = ParagraphStyle(
        "BodyText",
        parent=base["Normal"],
        fontSize=10,
        textColor=colors.HexColor("#334155"),
        spaceAfter=6,
        leading=15,
        fontName="Helvetica",
        alignment=TA_JUSTIFY,
    )
    bullet = ParagraphStyle(
        "BulletText",
        parent=body,
        leftIndent=14,
        spaceAfter=4,
        bulletIndent=4,
    )
    caption = ParagraphStyle(
        "Caption",
        parent=base["Normal"],
        fontSize=8,
        textColor=BRAND_GRAY,
        alignment=TA_CENTER,
        fontName="Helvetica-Oblique",
    )
    return {"title": title, "subtitle": subtitle, "section": section,
            "subsection": subsection, "body": body, "bullet": bullet, "caption": caption}


def _section_block(story, title: str, content: str, styles: dict):
    story.append(HRFlowable(width="100%", thickness=2, color=BRAND_BLUE, spaceAfter=4))
    story.append(Paragraph(title, styles["section"]))
    for line in content.split("\n"):
        line = line.strip()
        if not line:
            story.append(Spacer(1, 4))
            continue
        if line.startswith("##"):
            story.append(Paragraph(line.lstrip("#").strip(), styles["subsection"]))
        elif line.startswith(("- ", "• ", "* ", "✅", "⚠️")):
            story.append(Paragraph(f"• {line.lstrip('-•*✅⚠️').strip()}", styles["bullet"]))
        elif line.startswith("|"):
            pass  # skip markdown tables for now
        else:
            story.append(Paragraph(line, styles["body"]))


def generate_pdf_report(analysis: dict, file_names: list[str] | None = None) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
    )
    styles = _make_styles()
    story = []

    # ── Cover block ──────────────────────────────────────────────────────────
    cover_data = [[
        Paragraph("AI-POWERED PRODUCT STRATEGY REPORT", styles["title"]),
    ]]
    cover_table = Table(cover_data, colWidths=[doc.width])
    cover_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), BRAND_DARK),
        ("TOPPADDING", (0, 0), (-1, -1), 30),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 30),
        ("LEFTPADDING", (0, 0), (-1, -1), 20),
        ("RIGHTPADDING", (0, 0), (-1, -1), 20),
        ("ROUNDEDCORNERS", (0, 0), (-1, -1), [8, 8, 8, 8]),
    ]))
    story.append(cover_table)
    story.append(Spacer(1, 0.3 * cm))

    meta_rows = [
        ["Generated", datetime.now().strftime("%B %d, %Y  %H:%M")],
        ["Data Sources", ", ".join(file_names) if file_names else "Uploaded documents"],
        ["Prepared by", "AI Product Strategy Assistant"],
    ]
    meta_table = Table(meta_rows, colWidths=[4 * cm, doc.width - 4 * cm])
    meta_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("TEXTCOLOR", (0, 0), (0, -1), BRAND_GRAY),
        ("TEXTCOLOR", (1, 0), (1, -1), BRAND_DARK),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 0.5 * cm))

    # ── Sections ─────────────────────────────────────────────────────────────
    sections = [
        ("1. Executive Summary", "executive_summary"),
        ("2. Customer Insights Report", "customer_insights"),
        ("3. Market Research Summary", "market_insights"),
        ("4. Competitor Analysis", "competitor_analysis"),
        ("5. SWOT Analysis", "swot_analysis"),
        ("6. Feature Prioritization", "feature_priorities"),
        ("7. Strategic Recommendations", "strategy_recommendations"),
    ]

    for title, key in sections:
        content = analysis.get(key, "Analysis not yet generated.")
        if content:
            _section_block(story, title, content, styles)
            story.append(PageBreak())

    # ── Footer note ───────────────────────────────────────────────────────────
    story.append(Paragraph(
        "This report was generated by the AI Product Strategy Assistant. "
        "All insights are derived from uploaded business data using multi-agent AI analysis.",
        styles["caption"],
    ))

    doc.build(story)
    return buf.getvalue()
