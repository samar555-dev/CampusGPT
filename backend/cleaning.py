"""
cleaning.py
Step 2: Clean OCR-extracted text while preserving page metadata.

Implements all five mandatory cleaning operations explicitly:
1. Whitespace Removal
2. Header and Footer Removal
3. Page Number Removal
4. Duplicate Text Removal
5. Text Normalization
"""

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from backend.config import CLEANED_TEXT_PATH


def normalize_text(text: str) -> tuple[str, int]:
    """
    Normalize Unicode characters, smart quotes, dashes, ligatures, and minor OCR artifacts.
    Never invents missing text or alters handbook meaning.
    Returns (normalized_text, operation_count).
    """
    ops = 0

    # 1. Unicode NFKC normalization (e.g., ligatures like fi, fl)
    nfkc = unicodedata.normalize("NFKC", text)
    if nfkc != text:
        ops += 1
    text = nfkc

    # 2. Replace curly quotes, fancy dashes, and common OCR punctuation quirks
    replacements = [
        ("\u2018", "'"),
        ("\u2019", "'"),
        ("\u201c", '"'),
        ("\u201d", '"'),
        ("\u2014", "-"),
        ("\u2013", "-"),
        ("\u2022", "-"),
        ("ﬁ", "fi"),
        ("ﬂ", "fl"),
    ]
    for old, new in replacements:
        count = text.count(old)
        if count > 0:
            text = text.replace(old, new)
            ops += count

    # 3. Fix spaced punctuation such as "Rs ." -> "Rs." or "9 : 00" -> "9:00"
    text, c1 = re.subn(r"\bRs\s*\.", "Rs.", text)
    text, c2 = re.subn(r"\s+([,.;:!?])", r"\1", text)
    ops += c1 + c2

    return text, ops


def remove_headers_and_footers(text: str) -> tuple[str, int]:
    """
    Remove recurring document headers and footers while preserving real content
    and leaving visible page-number strings for remove_page_numbers().
    Returns (cleaned_text, removed_count).
    """
    header_pattern = re.compile(
        r"Greenfield\s+Institute\s+of\s+Technology\s*[\|\!\:\-lI]?\s*Student\s+Handbook\s+2026\s*[-–—]\s*2027",
        re.IGNORECASE,
    )
    footer_pattern = re.compile(
        r"Synthetic\s+Academic\s+Demonstration\s+Document\s*[-–—]?\s*Greenfield\s+Institute\s+of\s+Technology",
        re.IGNORECASE,
    )

    cleaned_lines = []
    removed_count = 0

    for line in text.splitlines():
        if not line.strip():
            cleaned_lines.append("")
            continue
        new_line, h_count = header_pattern.subn("", line)
        new_line, f_count = footer_pattern.subn("", new_line)
        removed_count += h_count + f_count
        if new_line.strip():
            cleaned_lines.append(new_line.strip())

    return "\n".join(cleaned_lines), removed_count


def remove_page_numbers(text: str) -> tuple[str, int]:
    """
    Remove visible page-number strings (e.g., 'Page 3 of 12') from text.
    Note: The true PDF page number remains safely stored in page metadata.
    Returns (cleaned_text, removed_count).
    """
    page_num_pattern = re.compile(
        r"Page\s+\d+\s+of\s+\d+",
        re.IGNORECASE,
    )
    cleaned_lines = []
    removed_count = 0

    for line in text.splitlines():
        if not line.strip():
            cleaned_lines.append("")
            continue
        new_line, count = page_num_pattern.subn("", line)
        if count > 0:
            removed_count += count
            if new_line.strip():
                cleaned_lines.append(new_line.strip())
        else:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines), removed_count


def _canonical_block(block: str) -> str:
    """Collapse whitespace and lowercase a paragraph block for duplicate detection."""
    return re.sub(r"\s+", " ", block).strip().lower()


def remove_duplicate_text(pages_text: list[str]) -> tuple[list[str], int]:
    """
    Detect and remove genuinely redundant non-content boilerplate blocks that repeat
    across 3 or more pages (and consecutive identical lines within a page).
    Unique rules and single-page policy clauses are preserved.
    Returns (updated_pages_text, removed_block_count).
    """
    # Step A: Count how many distinct pages each substantial paragraph block appears on
    block_page_counts: Counter = Counter()
    for page_text in pages_text:
        blocks = [b.strip() for b in re.split(r"\n\s*\n", page_text) if b.strip()]
        seen_on_page = set()
        for block in blocks:
            canon = _canonical_block(block)
            if len(canon) >= 50 and canon not in seen_on_page:
                seen_on_page.add(canon)
                block_page_counts[canon] += 1

    # Any long block appearing identically on >= 3 different pages is boilerplate
    boilerplate_blocks = {canon for canon, count in block_page_counts.items() if count >= 3}

    removed_count = 0
    cleaned_pages = []

    for page_text in pages_text:
        blocks = [b.strip() for b in re.split(r"\n\s*\n", page_text) if b.strip()]
        kept_blocks = []
        for block in blocks:
            canon = _canonical_block(block)
            if canon in boilerplate_blocks:
                removed_count += 1
                continue

            # Also remove consecutive identical non-empty lines if OCR duplicated a line
            lines = block.splitlines()
            dedup_lines = []
            prev_line = None
            for line in lines:
                norm_line = re.sub(r"\s+", " ", line).strip()
                if norm_line and norm_line == prev_line:
                    removed_count += 1
                    continue
                dedup_lines.append(line)
                if norm_line:
                    prev_line = norm_line
            kept_blocks.append("\n".join(dedup_lines))

        cleaned_pages.append("\n\n".join(kept_blocks))

    return cleaned_pages, removed_count


def remove_excess_whitespace(text: str) -> tuple[str, int]:
    """
    Normalize unnecessary spaces, tabs, and repeated blank lines.
    Joins soft-wrapped lines inside paragraphs while preserving paragraph breaks.
    Returns (cleaned_text, operation_count).
    """
    ops = 0

    # Replace tabs and multiple inline spaces
    text, c1 = re.subn(r"[ \t]+", " ", text)
    ops += c1

    # Strip spaces around newlines
    text, c2 = re.subn(r" *\n *", "\n", text)
    ops += c2

    # Join single line breaks inside paragraphs (so OCR line wraps become clean prose)
    # while keeping double line breaks as paragraph boundaries.
    paragraphs = re.split(r"\n{2,}", text.strip())
    normalized_paragraphs = []
    for para in paragraphs:
        lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
        if not lines:
            continue
        joined = " ".join(lines)
        if len(lines) > 1:
            ops += len(lines) - 1
        normalized_paragraphs.append(joined)

    cleaned = "\n\n".join(normalized_paragraphs).strip()
    if cleaned != text:
        ops += 1

    return cleaned, ops


def clean_extracted_pages(
    ocr_result: dict,
    output_path: Path = CLEANED_TEXT_PATH,
    force: bool = False,
) -> dict:
    """
    Run all 5 mandatory cleaning operations over the OCR-extracted pages.
    Preserves page numbers and source filename metadata.
    """
    if output_path.exists() and not force:
        with open(output_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if cached.get("pages"):
            return cached

    counts = {
        "Whitespace Removal": 0,
        "Header and Footer Removal": 0,
        "Page Number Removal": 0,
        "Duplicate Text Removal": 0,
        "Text Normalization": 0,
    }

    raw_pages = ocr_result["pages"]
    chars_before = sum(len(p["text"]) for p in raw_pages)

    # First pass per page: Normalization, Header/Footer removal, Page Number removal
    intermediate_texts = []
    for p in raw_pages:
        txt = p["text"]

        txt, norm_ops = normalize_text(txt)
        counts["Text Normalization"] += norm_ops

        txt, hf_ops = remove_headers_and_footers(txt)
        counts["Header and Footer Removal"] += hf_ops

        txt, pn_ops = remove_page_numbers(txt)
        counts["Page Number Removal"] += pn_ops

        intermediate_texts.append(txt)

    # Cross-page pass: Duplicate Text Removal
    dedup_texts, dup_ops = remove_duplicate_text(intermediate_texts)
    counts["Duplicate Text Removal"] += dup_ops

    # Final pass per page: Whitespace Removal
    cleaned_pages = []
    chars_after = 0
    for p, txt in zip(raw_pages, dedup_texts):
        cleaned_txt, ws_ops = remove_excess_whitespace(txt)
        counts["Whitespace Removal"] += ws_ops
        chars_after += len(cleaned_txt)

        cleaned_pages.append(
            {
                "page": p["page"],
                "source": p["source"],
                "chars_before": len(p["text"]),
                "chars_after": len(cleaned_txt),
                "text": cleaned_txt,
            }
        )

    sample_before = raw_pages[0]["text"][:300] if raw_pages else ""
    sample_after = cleaned_pages[0]["text"][:300] if cleaned_pages else ""

    result = {
        "file": ocr_result["file"],
        "chars_before": chars_before,
        "chars_after": chars_after,
        "counts": counts,
        "sample_before_page1": sample_before,
        "sample_after_page1": sample_after,
        "pages": cleaned_pages,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result


def print_step2_summary(clean_result: dict) -> None:
    """Print the required Step 2 cleaning statistics and before/after samples."""
    print("========== STEP 2: CLEAN ==========")
    print(f"Characters before cleaning: {clean_result['chars_before']}")
    print(f"Characters after cleaning: {clean_result['chars_after']}")
    print("Method | Count")
    ordered_methods = [
        "Whitespace Removal",
        "Header and Footer Removal",
        "Page Number Removal",
        "Duplicate Text Removal",
        "Text Normalization",
    ]
    for method in ordered_methods:
        print(f"{method} | {clean_result['counts'].get(method, 0)}")
    print("--- Sample BEFORE (page 1, first 300 characters) ---")
    print(clean_result["sample_before_page1"])
    print("--- Sample AFTER (page 1, first 300 characters) ---")
    print(clean_result["sample_after_page1"])
    print()
