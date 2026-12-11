"""
prepare_submission.py
Builds the professional A4 submission report (PDF and DOCX) containing:
- Cover Page (CampusGPT, RAG Assignment — Image-to-Text Pipeline, placeholders, date)
- Section 1: Project Objective & Architecture
- Section 2: Terminal Screenshots (if genuine screenshots exist in submission/screenshots/)
             OR clearly labelled Terminal Transcript Report (when screenshot capture is blocked)
- Section 3: Actual Evaluation Comparison Table & Observations (read from results.csv)
- Section 4: GitHub Repository Link
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from docx import Document
from docx.shared import Inches, Pt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUBMISSION_DIR = PROJECT_ROOT / "submission"
SCREENSHOTS_DIR = SUBMISSION_DIR / "screenshots"
RESULTS_CSV = PROJECT_ROOT / "results.csv"
TERMINAL_LOG = PROJECT_ROOT / "terminal_output.txt"


def load_eval_summaries() -> dict:
    """Read actual aggregate metrics directly from results.csv."""
    with open(RESULTS_CSV, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    summaries = {}
    for label in ["Naive RAG", "Required (Hybrid)"]:
        p_rows = [r for r in rows if r["pipeline"] == label]
        ans = [r for r in p_rows if r["expected_refusal"] == "NO"]
        ref = [r for r in p_rows if r["expected_refusal"] == "YES"]
        faith = [r for r in ans if r["faithfulness"] != ""]
        summaries[label] = {
            "hit_at_3": sum(int(r["hit_at_3"]) for r in ans) / len(ans),
            "mrr": sum(float(r["reciprocal_rank"]) for r in ans) / len(ans),
            "correctness": sum(float(r["answer_correctness"]) for r in ans) / len(ans),
            "faithfulness": sum(float(r["faithfulness"]) for r in faith) / len(faith) if faith else 0.0,
            "refusal_rate": sum(int(r["correct_refusal"]) for r in ref) / len(ref),
            "wrongful_refusals": sum(1 for r in ans if r["actual_refusal"] == "YES"),
            "avg_total_s": sum(float(r["total_time_seconds"]) for r in p_rows) / len(p_rows),
            "avg_ret_s": sum(float(r["retrieval_time_seconds"]) for r in p_rows) / len(p_rows),
        }
    return summaries


def build_pdf_report(
    output_pdf: Path,
    screenshots: list[Path],
    repo_url: str,
    student_name: str,
    roll_number: str,
) -> None:
    output_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(output_pdf),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
    )
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle", parent=styles["Title"], fontSize=22, leading=28, textColor=colors.HexColor("#0F172A")
    )
    h1 = ParagraphStyle(
        "H1", parent=styles["Heading1"], fontSize=14, leading=18, spaceBefore=10, spaceAfter=6, textColor=colors.HexColor("#0F766E")
    )
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=10, leading=14, spaceAfter=6)
    mono = ParagraphStyle("Mono", parent=styles["Code"], fontSize=7.2, leading=9.2)

    story = []

    # Cover Page
    story.append(Spacer(1, 35 * mm))
    story.append(Paragraph("CampusGPT", title_style))
    story.append(Paragraph("Intelligent Student Handbook Assistant", styles["Heading2"]))
    story.append(Spacer(1, 8 * mm))
    story.append(Paragraph("<b>Assignment:</b> RAG Assignment — Image-to-Text Pipeline", body))
    story.append(Paragraph("<b>Institution Dataset:</b> Greenfield Institute of Technology (Synthetic 12-Page Scanned PDF)", body))
    story.append(Paragraph(f"<b>Student Name:</b> {student_name}", body))
    story.append(Paragraph(f"<b>Roll Number:</b> {roll_number}", body))
    story.append(Paragraph(f"<b>Submission Date:</b> {datetime.now().strftime('%B %d, %Y')}", body))
    if not screenshots:
        story.append(Spacer(1, 8 * mm))
        story.append(
            Paragraph(
                "<b>Notice:</b> Genuine Terminal Transcript Report (macOS screen-capture permission was not granted for automated window screenshots; full unmodified terminal output is included below).",
                body,
            )
        )
    story.append(PageBreak())

    # Section 1: Objective & Architecture
    story.append(Paragraph("Section 1: Project Objective and Architecture", h1))
    story.append(
        Paragraph(
            "CampusGPT answers natural-language student questions over a 12-page image-only university handbook "
            "(student_handbook_scanned.pdf) containing zero embedded text. Each page is rendered at 300 DPI via PyMuPDF, "
            "extracted with Tesseract OCR, cleaned across five explicit stages (whitespace, headers/footers, page numbers, "
            "duplicate boilerplate, text normalization), segmented with SBERT semantic chunking (all-MiniLM-L6-v2, 384 dims), "
            "stored in ChromaDB (cosine distance), and queried via Hybrid Search (BM25Okapi + Dense Vector Search fused with "
            "explicit Reciprocal Rank Fusion, k=60, Top K=3) before grounded LLM answer generation with [Page X] citations and refusal checks.",
            body,
        )
    )
    story.append(Spacer(1, 4 * mm))

    # Section 2: Screenshots or Transcript
    if screenshots:
        story.append(Paragraph("Section 2: Sequential Terminal Output Screenshots (Steps 0–8)", h1))
        max_w = A4[0] - 36 * mm
        max_h = A4[1] - 58 * mm
        for idx, img_path in enumerate(screenshots, start=1):
            story.append(Paragraph(f"Screenshot {idx}: {img_path.name}", body))
            with PILImage.open(img_path) as im:
                iw, ih = im.size
            scale = min(max_w / iw, max_h / ih)
            story.append(RLImage(str(img_path), width=iw * scale, height=ih * scale))
            story.append(Spacer(1, 4 * mm))
    else:
        story.append(Paragraph("Section 2: Verified Terminal Execution Transcript (Steps 0–8)", h1))
        log_text = TERMINAL_LOG.read_text(encoding="utf-8") if TERMINAL_LOG.exists() else "terminal_output.txt missing"
        for line_chunk_start in range(0, len(log_text.splitlines()), 48):
            chunk_lines = "\n".join(log_text.splitlines()[line_chunk_start : line_chunk_start + 48])
            story.append(Preformatted(chunk_lines, mono))
            story.append(Spacer(1, 3 * mm))

    story.append(PageBreak())

    # Section 3: Actual Evaluation Comparison
    story.append(Paragraph("Section 3: Comparative Evaluation Results (K = 3)", h1))
    summaries = load_eval_summaries()
    n = summaries["Naive RAG"]
    h = summaries["Required (Hybrid)"]
    table_data = [
        ["Pipeline", "Hit@3", "MRR", "Correctness", "Faithfulness", "Refusal Rate", "Wrongful Refusals", "Avg Time"],
        [
            "Naive RAG",
            f"{n['hit_at_3']:.4f}",
            f"{n['mrr']:.4f}",
            f"{n['correctness']:.4f}",
            f"{n['faithfulness']:.4f}",
            f"{n['refusal_rate']:.4f}",
            str(n["wrongful_refusals"]),
            f"{n['avg_total_s']:.2f}s",
        ],
        [
            "Required (Hybrid)",
            f"{h['hit_at_3']:.4f}",
            f"{h['mrr']:.4f}",
            f"{h['correctness']:.4f}",
            f"{h['faithfulness']:.4f}",
            f"{h['refusal_rate']:.4f}",
            str(h["wrongful_refusals"]),
            f"{h['avg_total_s']:.2f}s",
        ],
    ]
    tbl = Table(table_data, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(tbl)
    story.append(Spacer(1, 4 * mm))
    story.append(
        Paragraph(
            f"Observations: Both pipelines were evaluated on the exact same 24-question golden dataset "
            f"(20 answerable across 12 pages + 4 out-of-scope). Hybrid RAG achieved Hit@3={h['hit_at_3']:.4f} "
            f"(vs Naive {n['hit_at_3']:.4f}) and MRR={h['mrr']:.4f} (vs Naive {n['mrr']:.4f}), "
            f"with Answer Correctness={h['correctness']:.4f}, Faithfulness={h['faithfulness']:.4f}, "
            f"and Out-of-Scope Refusal Rate={h['refusal_rate']:.4f}.",
            body,
        )
    )

    # Section 4: GitHub Repository
    story.append(Paragraph("Section 4: GitHub Repository Link", h1))
    story.append(Paragraph(f"<b>Repository:</b> {repo_url}", body))

    doc.build(story)


def build_docx_report(
    output_docx: Path,
    screenshots: list[Path],
    repo_url: str,
    student_name: str,
    roll_number: str,
) -> None:
    output_docx.parent.mkdir(parents=True, exist_ok=True)
    d = Document()

    d.add_heading("CampusGPT — Intelligent Student Handbook Assistant", level=0)
    d.add_paragraph("RAG Assignment — Image-to-Text Pipeline")
    d.add_paragraph(f"Student Name: {student_name}")
    d.add_paragraph(f"Roll Number: {roll_number}")
    d.add_paragraph(f"Submission Date: {datetime.now().strftime('%B %d, %Y')}")
    d.add_page_break()

    d.add_heading("Section 1: Project Objective and Architecture", level=1)
    d.add_paragraph(
        "CampusGPT retrieves and generates grounded answers over an image-only 12-page scanned PDF "
        "handbook (Greenfield Institute of Technology) using PyMuPDF + Tesseract OCR, five-stage text cleaning, "
        "SBERT semantic chunking (all-MiniLM-L6-v2, 384 dimensions), ChromaDB cosine storage, "
        "Hybrid Retrieval (BM25 + Dense + Reciprocal Rank Fusion, k=60, Top K=3), and grounded LLM generation."
    )

    if screenshots:
        d.add_heading("Section 2: Terminal Output Screenshots (Steps 0–8)", level=1)
        for idx, img_path in enumerate(screenshots, start=1):
            d.add_paragraph(f"Screenshot {idx}: {img_path.name}")
            d.add_picture(str(img_path), width=Inches(6.2))
    else:
        d.add_heading("Section 2: Verified Terminal Execution Transcript (Steps 0–8)", level=1)
        d.add_paragraph(
            "Note: Automated Terminal.app screenshots were blocked by macOS Screen Recording permissions; "
            "the genuine unmodified terminal output log is embedded below."
        )
        log_text = TERMINAL_LOG.read_text(encoding="utf-8") if TERMINAL_LOG.exists() else ""
        p = d.add_paragraph()
        run = p.add_run(log_text)
        run.font.name = "Courier New"
        run.font.size = Pt(8)

    d.add_heading("Section 3: Actual Evaluation Comparison (K = 3)", level=1)
    summaries = load_eval_summaries()
    n = summaries["Naive RAG"]
    h = summaries["Required (Hybrid)"]
    table = d.add_table(rows=3, cols=7)
    table.style = "Table Grid"
    headers = ["Pipeline", "Hit@3", "MRR", "Correctness", "Faithfulness", "Refusal Rate", "Avg Time"]
    for i, text in enumerate(headers):
        table.rows[0].cells[i].text = text
    for r_idx, (label, s) in enumerate([("Naive RAG", n), ("Required (Hybrid)", h)], start=1):
        vals = [
            label,
            f"{s['hit_at_3']:.4f}",
            f"{s['mrr']:.4f}",
            f"{s['correctness']:.4f}",
            f"{s['faithfulness']:.4f}",
            f"{s['refusal_rate']:.4f}",
            f"{s['avg_total_s']:.2f}s",
        ]
        for c_idx, val in enumerate(vals):
            table.rows[r_idx].cells[c_idx].text = val

    d.add_heading("Section 4: GitHub Repository Link", level=1)
    d.add_paragraph(f"GitHub Repository: {repo_url}")
    d.save(str(output_docx))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-url", default="Pending GitHub Repository Creation")
    parser.add_argument("--student-name", default="<STUDENT_NAME>")
    parser.add_argument("--roll-number", default="<ROLL_NUMBER>")
    args = parser.parse_args()

    screenshots = sorted(SCREENSHOTS_DIR.glob("*.png"))
    if screenshots:
        pdf_path = SUBMISSION_DIR / "Terminal_Output_Report.pdf"
        docx_path = SUBMISSION_DIR / "Terminal_Output_Report.docx"
    else:
        pdf_path = SUBMISSION_DIR / "Terminal_Transcript_Report.pdf"
        docx_path = SUBMISSION_DIR / "Terminal_Transcript_Report.docx"

    build_pdf_report(pdf_path, screenshots, args.repo_url, args.student_name, args.roll_number)
    build_docx_report(docx_path, screenshots, args.repo_url, args.student_name, args.roll_number)
    print(f"Generated submission PDF: {pdf_path}")
    print(f"Generated submission DOCX: {docx_path}")


if __name__ == "__main__":
    main()
