"""
AI MCQ Exam Checker & Marksheet Generator (Gemini Vision Edition)
-----------------------------------------------------------------
Production-ready Streamlit application using PyMuPDF, Pillow, Google GenAI SDK,
and FPDF2 for automated batch MCQ grading and consolidated marksheet generation.
"""

from __future__ import annotations

import io
import json
import os
import random
import re
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

try:
    import pymupdf as fitz  # PyMuPDF (modern canonical import)
except ImportError:
    import fitz

import pandas as pd
import streamlit as st
from fpdf import FPDF
from fpdf.enums import XPos, YPos
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from PIL import Image, ImageOps


# ==============================================================================
# CONFIGURATION & CONSTANTS
# ==============================================================================

VISION_MODELS: Dict[str, str] = {
    "Gemini 3.5 Flash-Lite (Recommended)": "gemini-3.5-flash-lite",
    "Gemini 3.8 Flash (High Accuracy)": "gemini-3.8-flash",
    "Gemini 2.5 Flash-Lite": "gemini-2.5-flash-lite",
}

MAX_IMAGE_DIM_PX = 2048
TARGET_MAX_IMAGE_BYTES = 3_500_000
PDF_RENDER_DPI = 200
MAX_API_RETRIES = 4
BASE_BACKOFF_SECONDS = 1.8

VALID_OPTION_LETTERS = {"A", "B", "C", "D", "E"}


# ==============================================================================
# DATA STRUCTURES
# ==============================================================================

@dataclass
class PaperPage:
    """Represents a single normalized exam sheet image in the grading queue."""
    paper_number: int
    source_filename: str
    page_index: int
    image: Image.Image
    jpeg_bytes: bytes


@dataclass
class QuestionResult:
    """Represents a single MCQ item after deterministic Python verification."""
    question_number: int
    question_label: str
    question_snippet: str
    student_marked: str
    correct_option: str
    status: str  # "Correct", "Wrong", "Unattempted", "Double-Marked"
    explanation: str


@dataclass
class PaperGradeResult:
    """Complete graded output for one student paper."""
    paper_number: int
    source_filename: str
    student_name: str
    roll_number: str
    class_section: str
    subject: str
    questions: List[QuestionResult] = field(default_factory=list)
    correct_count: int = 0
    total_questions: int = 0
    obtained_marks_10: float = 0.0
    error_message: Optional[str] = None
    model_used: str = ""


# ==============================================================================
# CUSTOM ACADEMIC DASHBOARD STYLING
# ==============================================================================

def inject_custom_css() -> None:
    """Applies clean academic dashboard styling to the Streamlit interface."""
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.75rem;
            padding-bottom: 3rem;
            max-width: 1200px;
        }
        .hero-banner {
            background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
            color: #ffffff;
            padding: 1.5rem 1.8rem;
            border-radius: 14px;
            margin-bottom: 1.5rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
        }
        .hero-banner h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #ffffff;
        }
        .hero-banner p {
            margin: 0;
            font-size: 0.96rem;
            color: #cbd5e1;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1rem 1.2rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #64748b;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0f172a;
        }
        .student-meta-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 0.75rem;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.9rem;
        }
        .meta-item-label {
            font-size: 0.72rem;
            font-weight: 600;
            text-transform: uppercase;
            color: #64748b;
        }
        .meta-item-val {
            font-size: 0.95rem;
            font-weight: 600;
            color: #0f172a;
        }
        .score-pill-pass {
            display: inline-block;
            background: #dcfce7;
            color: #166534;
            border: 1px solid #86efac;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.9rem;
        }
        .score-pill-fail {
            display: inline-block;
            background: #fee2e2;
            color: #991b1b;
            border: 1px solid #fca5a5;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.9rem;
        }
        .error-card {
            background: #fef2f2;
            border-left: 4px solid #dc2626;
            padding: 0.85rem 1rem;
            border-radius: 8px;
            color: #7f1d1d;
            font-size: 0.92rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# API KEY SECURITY & REDACTION HELPERS
# ==============================================================================

def redact_secrets(text: Any, active_key: str = "") -> str:
    """
    Scrubs user-provided API keys and sensitive tokens from any error string
    before it is rendered in the UI or written to a PDF report.
    """
    msg = str(text)
    if active_key:
        msg = msg.replace(active_key, "[REDACTED_API_KEY]")
    msg = re.sub(r"(AQ\.[A-Za-z0-9_\-\.]{16,}|AIza[A-Za-z0-9_\-]{20,})", "[REDACTED_API_KEY]", msg)
    msg = re.sub(r"([?&]key=)[^&\s]+", r"\1[REDACTED]", msg, flags=re.IGNORECASE)
    return msg


# ==============================================================================
# BRANCH 1: ZERO-DEPENDENCY PDF & BATCH IMAGE INGESTION
# ==============================================================================

def normalize_to_rgb(img: Image.Image) -> Image.Image:
    """Applies EXIF orientation and converts any image mode cleanly to RGB."""
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        background = Image.new("RGB", img.size, (255, 255, 255))
        rgba_img = img.convert("RGBA")
        background.paste(rgba_img, mask=rgba_img.split()[3])
        return background
    if img.mode != "RGB":
        return img.convert("RGB")
    return img


def compress_image_to_jpeg_bytes(img: Image.Image) -> Tuple[Image.Image, bytes]:
    """
    Resizes an RGB image to MAX_IMAGE_DIM_PX and encodes as JPEG bytes,
    stepping down quality if needed to stay within payload limits.
    """
    working = normalize_to_rgb(img)
    max_side = max(working.width, working.height)
    if max_side > MAX_IMAGE_DIM_PX:
        scale = MAX_IMAGE_DIM_PX / float(max_side)
        new_size = (int(working.width * scale), int(working.height * scale))
        working = working.resize(new_size, Image.Resampling.LANCZOS)

    for quality in (88, 78, 68, 55):
        buf = io.BytesIO()
        working.save(buf, format="JPEG", quality=quality, optimize=True)
        raw_bytes = buf.getvalue()
        if len(raw_bytes) <= TARGET_MAX_IMAGE_BYTES or quality == 55:
            return working, raw_bytes

    return working, b""


def ingest_uploaded_files(uploaded_files: List[Any]) -> Tuple[List[PaperPage], List[str]]:
    """
    Converts mixed batch uploads (PDFs + images) into sequential PaperPage objects.
    Uses PyMuPDF (fitz) for PDFs so no OS-level poppler binary is required.
    """
    pages: List[PaperPage] = []
    ingestion_warnings: List[str] = []
    paper_counter = 1

    for file_obj in uploaded_files:
        filename = getattr(file_obj, "name", f"upload_{paper_counter}")
        ext = os.path.splitext(filename)[1].lower()
        raw_bytes = file_obj.getvalue()

        if ext == ".pdf":
            try:
                doc = fitz.open(stream=raw_bytes, filetype="pdf")
                if doc.page_count == 0:
                    ingestion_warnings.append(f"'{filename}' contains 0 pages and was skipped.")
                    doc.close()
                    continue

                zoom = PDF_RENDER_DPI / 72.0
                matrix = fitz.Matrix(zoom, zoom)

                for page_idx in range(doc.page_count):
                    page = doc.load_page(page_idx)
                    pix = page.get_pixmap(matrix=matrix, alpha=False)
                    pil_img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    resized_img, jpeg_bytes = compress_image_to_jpeg_bytes(pil_img)

                    pages.append(
                        PaperPage(
                            paper_number=paper_counter,
                            source_filename=filename,
                            page_index=page_idx + 1,
                            image=resized_img,
                            jpeg_bytes=jpeg_bytes,
                        )
                    )
                    paper_counter += 1
                doc.close()
            except Exception as exc:
                ingestion_warnings.append(f"Could not render PDF '{filename}': {exc}")

        elif ext in {".png", ".jpg", ".jpeg", ".webp"}:
            try:
                pil_img = Image.open(io.BytesIO(raw_bytes))
                resized_img, jpeg_bytes = compress_image_to_jpeg_bytes(pil_img)
                pages.append(
                    PaperPage(
                        paper_number=paper_counter,
                        source_filename=filename,
                        page_index=1,
                        image=resized_img,
                        jpeg_bytes=jpeg_bytes,
                    )
                )
                paper_counter += 1
            except Exception as exc:
                ingestion_warnings.append(f"Could not read image '{filename}': {exc}")
        else:
            ingestion_warnings.append(f"Unsupported file format '{filename}' was skipped.")

    return pages, ingestion_warnings


# ==============================================================================
# CUSTOM ANSWER KEY PARSING
# ==============================================================================

def parse_custom_answer_key(raw_key: str) -> Dict[int, str]:
    """
    Parses teacher-supplied answer keys in flexible formats:
      - '1:A, 2:C, 3:B'
      - 'Q1: A\nQ2: C'
      - '1. A, 2. B'
      - 'A, C, B, D' (positional 1-indexed fallback)
    """
    cleaned = raw_key.strip()
    if not cleaned:
        return {}

    key_map: Dict[int, str] = {}
    paired_matches = re.findall(
        r"(?:Q|q)?\s*(\d+)\s*[:.\-\)]\s*([A-Ea-e])\b",
        cleaned,
    )
    if paired_matches:
        for q_num_str, opt in paired_matches:
            key_map[int(q_num_str)] = opt.upper()
        return key_map

    tokens = re.findall(r"\b([A-Ea-e])\b", cleaned)
    for idx, opt in enumerate(tokens, start=1):
        key_map[idx] = opt.upper()
    return key_map


# ==============================================================================
# BRANCH 2: GEMINI VISION PIPELINE & STRICT JSON PARSING
# ==============================================================================

def build_vision_prompt(
    grading_mode: str,
    custom_key: Dict[int, str],
) -> str:
    """Builds a strict Vision-OCR/OMR prompt enforcing structured JSON output."""
    if grading_mode == "Custom Answer Key" and custom_key:
        key_preview = ", ".join(f"{k}:{v}" for k, v in sorted(custom_key.items()))
        solving_instruction = (
            f"A teacher-supplied Master Answer Key is provided: [{key_preview}]. "
            "Use the Master Answer Key option as `correct_option` for each matching "
            "question number, and provide a concise 1-line academic explanation why "
            "that option is correct."
        )
    else:
        solving_instruction = (
            "Carefully read and solve every detected MCQ across any academic subject "
            "(Science, Math, English, History, Computer Science, etc.) to determine "
            "the single verified `correct_option` (A, B, C, D, or E) and write a "
            "concise 1-line explanation."
        )

    return f"""You are an expert Optical Mark Recognition (OMR) and Exam Grading Vision AI.
Analyze the attached student MCQ answer sheet image carefully.

TASK 1 — STUDENT METADATA EXTRACTION:
Extract handwritten or printed student details from the header/top of the sheet:
- `student_name`: Full name (use "Not Mentioned" if blank or absent)
- `roll_number`: Roll/ID number (use "Not Mentioned" if blank or absent)
- `class_section`: Class, grade, or section (use "Not Mentioned" if blank or absent)
- `subject`: Subject or course name (use "Not Mentioned" if blank or absent)

TASK 2 — VISUAL MARK DETECTION (ANY STYLE):
Detect every MCQ question in sequential order (1, 2, 3, ...).
Identify which option letter (A, B, C, D, or E) the student marked using ANY marking style:
- Tick mark (✓), checkmark, or cross next to/on an option
- Circled letter or circled option text
- Filled/shaded OMR bubble
- Underlined or highlighted option

CRITICAL MARKING RULES:
- If NO option is marked for a question, set `student_marked` to "Unattempted".
- If TWO OR MORE options are marked for the same question, set `student_marked` to "Double-Marked".
- Otherwise, set `student_marked` to the single uppercase letter ("A", "B", "C", "D", or "E").

TASK 3 — ANSWER VERIFICATION:
{solving_instruction}

OUTPUT FORMAT:
Return ONLY a valid JSON object matching this exact schema (no markdown, no extra text):
{{
  "student_name": "string",
  "roll_number": "string",
  "class_section": "string",
  "subject": "string",
  "questions": [
    {{
      "question_number": 1,
      "question_snippet": "Brief 6-14 word summary of the question",
      "student_marked": "A | B | C | D | E | Unattempted | Double-Marked",
      "correct_option": "A | B | C | D | E",
      "explanation": "Concise 1-line explanation of the correct answer."
    }}
  ]
}}"""


def parse_vision_json(raw_text: str) -> Dict[str, Any]:
    """
    Robustly parses JSON from LLM output, stripping <think> blocks,
    markdown fences, and trailing prose if present.
    """
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidate = cleaned[start : end + 1]
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("Model response did not contain a valid JSON object.")


def call_gemini_vision_with_retry(
    client: genai.Client,
    active_key: str,
    primary_model: str,
    fallback_model: str,
    jpeg_bytes: bytes,
    prompt: str,
) -> Tuple[Dict[str, Any], str]:
    """
    Calls Gemini Vision API via google-genai SDK with exponential backoff for
    rate limits/transient errors and falls back to secondary model if needed.
    """
    models_to_try = [primary_model]
    if fallback_model and fallback_model != primary_model:
        models_to_try.append(fallback_model)

    last_error: Optional[Exception] = None
    image_part = types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg")

    for model_id in models_to_try:
        for attempt in range(MAX_API_RETRIES):
            try:
                response = client.models.generate_content(
                    model=model_id,
                    contents=[prompt, image_part],
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        max_output_tokens=4096,
                        response_mime_type="application/json",
                    ),
                )
                content = response.text or ""
                parsed_json = parse_vision_json(content)
                return parsed_json, model_id

            except genai_errors.APIError as exc:
                last_error = exc
                status_code = getattr(exc, "code", None)
                if status_code in (400, 401, 403, 404):
                    break
                sleep_s = BASE_BACKOFF_SECONDS * (2 ** attempt) + random.uniform(0.2, 0.8)
                time.sleep(sleep_s)
            except Exception as exc:
                last_error = exc
                if attempt < MAX_API_RETRIES - 1:
                    time.sleep(1.0)

    safe_err = redact_secrets(last_error, active_key)
    raise RuntimeError(f"Gemini Vision API failed: {safe_err}")


# ==============================================================================
# BRANCH 3: DETERMINISTIC PYTHON SCORING & NORMALIZATION
# ==============================================================================

def _normalize_metadata_field(value: Any) -> str:
    """Normalizes student metadata fields with a clean fallback."""
    if value is None:
        return "Not Mentioned"
    text = str(value).strip()
    if not text or text.lower() in {"none", "null", "n/a", "na", "blank", "unknown", "-"}:
        return "Not Mentioned"
    return text


def _normalize_option_value(raw_val: Any, is_student_mark: bool = False) -> str:
    """Normalizes option letters and detects Unattempted / Double-Marked states."""
    if raw_val is None:
        return "Unattempted" if is_student_mark else "?"
    text = str(raw_val).strip()
    upper = text.upper()

    if is_student_mark:
        if not text or any(tok in upper for tok in ("UNATTEMPTED", "BLANK", "NONE", "N/A", "SKIPPED", "EMPTY")):
            return "Unattempted"
        if any(tok in upper for tok in ("DOUBLE", "MULTIPLE", "BOTH", "TWO")):
            return "Double-Marked"

    letters = re.findall(r"\b([A-E])\b", upper)
    if not letters and len(upper) == 1 and upper in VALID_OPTION_LETTERS:
        letters = [upper]

    if is_student_mark:
        if len(letters) > 1:
            return "Double-Marked"
        if len(letters) == 1:
            return letters[0]
        return "Unattempted"

    return letters[0] if letters else (upper[:1] if upper else "?")


def evaluate_paper_deterministically(
    page: PaperPage,
    raw_json: Dict[str, Any],
    grading_mode: str,
    custom_key: Dict[int, str],
    model_used: str,
) -> PaperGradeResult:
    """
    Computes exact per-question statuses and scales total score to 10.0 in Python.
    Never trusts LLM arithmetic.
    """
    student_name = _normalize_metadata_field(raw_json.get("student_name"))
    roll_number = _normalize_metadata_field(raw_json.get("roll_number"))
    class_section = _normalize_metadata_field(raw_json.get("class_section"))
    subject = _normalize_metadata_field(raw_json.get("subject"))

    raw_questions = raw_json.get("questions", [])
    if not isinstance(raw_questions, list) or len(raw_questions) == 0:
        return PaperGradeResult(
            paper_number=page.paper_number,
            source_filename=page.source_filename,
            student_name=student_name,
            roll_number=roll_number,
            class_section=class_section,
            subject=subject,
            error_message="No MCQ questions were detected on this sheet.",
            model_used=model_used,
        )

    parsed_questions: List[QuestionResult] = []
    for idx, q_item in enumerate(raw_questions, start=1):
        if not isinstance(q_item, dict):
            continue

        raw_q_num = q_item.get("question_number", idx)
        try:
            q_num = int(re.sub(r"[^\d]", "", str(raw_q_num)) or idx)
        except ValueError:
            q_num = idx

        snippet = str(q_item.get("question_snippet") or q_item.get("question_text") or f"Question {q_num}").strip()
        student_marked = _normalize_option_value(q_item.get("student_marked"), is_student_mark=True)

        if grading_mode == "Custom Answer Key" and q_num in custom_key:
            correct_option = custom_key[q_num]
        else:
            correct_option = _normalize_option_value(q_item.get("correct_option"), is_student_mark=False)

        if student_marked == "Unattempted":
            status = "Unattempted"
        elif student_marked == "Double-Marked":
            status = "Double-Marked"
        elif student_marked == correct_option and correct_option in VALID_OPTION_LETTERS:
            status = "Correct"
        else:
            status = "Wrong"

        explanation = str(q_item.get("explanation") or "No explanation provided.").strip()

        parsed_questions.append(
            QuestionResult(
                question_number=q_num,
                question_label=f"Q{q_num}",
                question_snippet=snippet,
                student_marked=student_marked,
                correct_option=correct_option,
                status=status,
                explanation=explanation,
            )
        )

    parsed_questions.sort(key=lambda item: item.question_number)

    total_q = len(parsed_questions)
    correct_q = sum(1 for item in parsed_questions if item.status == "Correct")
    scaled_10 = round((correct_q / total_q) * 10.0, 2) if total_q > 0 else 0.0

    return PaperGradeResult(
        paper_number=page.paper_number,
        source_filename=page.source_filename,
        student_name=student_name,
        roll_number=roll_number,
        class_section=class_section,
        subject=subject,
        questions=parsed_questions,
        correct_count=correct_q,
        total_questions=total_q,
        obtained_marks_10=scaled_10,
        model_used=model_used,
    )


# ==============================================================================
# UNICODE-SAFE STRUCTURED PDF REPORT GENERATOR
# ==============================================================================

def sanitize_pdf_text(text: Any) -> str:
    """
    Sanitizes arbitrary Unicode strings into Latin-1 safe text so FPDF2
    never raises encoding exceptions on symbols like checkmarks or dashes.
    """
    if text is None:
        return ""
    s = str(text)
    replacements = {
        "✓": "[OK]",
        "✔": "[OK]",
        "✗": "[X]",
        "✘": "[X]",
        "×": "x",
        "÷": "/",
        "−": "-",
        "–": "-",
        "—": "-",
        "•": "*",
        "…": "...",
        "“": '"',
        "”": '"',
        "‘": "'",
        "’": "'",
        "→": "->",
        "←": "<-",
        "≥": ">=",
        "≤": "<=",
        "≠": "!=",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        s = s.replace(src, dst)

    s = unicodedata.normalize("NFKD", s)
    return s.encode("latin-1", errors="replace").decode("latin-1")


class ExamReportPDF(FPDF):
    """Custom multi-page academic PDF report with running header and footer."""

    def header(self) -> None:
        self.set_font("Helvetica", "B", 10)
        self.set_text_color(30, 58, 138)
        self.cell(
            0,
            7,
            sanitize_pdf_text("AI MCQ Exam Checker - Automated Grading & Marksheet Report"),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
            align="L",
        )
        self.set_draw_color(203, 213, 225)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(4)

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, sanitize_pdf_text(f"Page {self.page_no()} of {{nb}}"), align="C")


def generate_pdf_report(
    results: List[PaperGradeResult],
    pass_threshold: float,
) -> bytes:
    """
    Builds a complete, multi-page PDF containing:
      1. Individual student metadata, paper number, score out of 10, and MCQ breakdown.
      2. Final Consolidated Master Marksheet Summary Table.
    """
    pdf = ExamReportPDF(orientation="P", unit="mm", format="A4")
    pdf.alias_nb_pages()
    pdf.set_auto_page_break(auto=True, margin=16)

    for res in results:
        pdf.add_page()

        pdf.set_fill_color(15, 23, 42)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("Helvetica", "B", 13)
        header_title = sanitize_pdf_text(
            f"Paper #{res.paper_number}  |  {res.student_name}  ({res.source_filename})"
        )
        pdf.cell(0, 10, header_title, fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(3)

        pdf.set_text_color(15, 23, 42)
        pdf.set_font("Helvetica", "", 10)
        is_pass = res.obtained_marks_10 >= pass_threshold and res.error_message is None
        status_label = "PASS" if is_pass else ("ERROR" if res.error_message else "FAIL")

        meta_rows = [
            ("Student Name", res.student_name, "Roll Number", res.roll_number),
            ("Class / Section", res.class_section, "Subject", res.subject),
            (
                "Raw Score",
                f"{res.correct_count} / {res.total_questions}" if res.total_questions else "0 / 0",
                "Obtained Marks",
                f"{res.obtained_marks_10:.2f} / 10 ({status_label})",
            ),
        ]
        pdf.set_fill_color(248, 250, 252)
        pdf.set_draw_color(203, 213, 225)
        for lbl1, val1, lbl2, val2 in meta_rows:
            pdf.set_font("Helvetica", "B", 9)
            pdf.cell(32, 7, sanitize_pdf_text(lbl1), border=1, fill=True)
            pdf.set_font("Helvetica", "", 9)
            pdf.cell(63, 7, sanitize_pdf_text(val1), border=1)
            pdf.set_font("Helvetica", "B", 9)
            pdf.cell(32, 7, sanitize_pdf_text(lbl2), border=1, fill=True)
            pdf.set_font("Helvetica", "", 9)
            pdf.cell(63, 7, sanitize_pdf_text(val2), border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        pdf.ln(5)

        if res.error_message:
            pdf.set_text_color(185, 28, 28)
            pdf.set_font("Helvetica", "B", 10)
            pdf.multi_cell(0, 6, sanitize_pdf_text(f"Processing Error: {res.error_message}"))
            continue

        pdf.set_text_color(15, 23, 42)
        pdf.set_font("Helvetica", "B", 11)
        pdf.cell(0, 7, sanitize_pdf_text("Sequence-Wise MCQ Breakdown"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(1)

        pdf.set_font("Helvetica", "", 8.5)
        with pdf.table(
            col_widths=(14, 52, 22, 20, 24, 58),
            text_align=("CENTER", "LEFT", "CENTER", "CENTER", "CENTER", "LEFT"),
            line_height=5.2,
            padding=1.8,
        ) as table:
            hdr = table.row()
            pdf.set_font("Helvetica", "B", 8.5)
            for col_name in ("Q#", "Question Snippet", "Marked", "Correct", "Status", "Explanation"):
                hdr.cell(sanitize_pdf_text(col_name))

            pdf.set_font("Helvetica", "", 8.2)
            for q in res.questions:
                row = table.row()
                row.cell(sanitize_pdf_text(q.question_label))
                row.cell(sanitize_pdf_text(q.question_snippet))
                row.cell(sanitize_pdf_text(q.student_marked))
                row.cell(sanitize_pdf_text(q.correct_option))
                row.cell(sanitize_pdf_text(q.status))
                row.cell(sanitize_pdf_text(q.explanation))

    pdf.add_page()
    pdf.set_fill_color(30, 58, 138)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(
        0,
        11,
        sanitize_pdf_text("Consolidated Master Marksheet Summary"),
        fill=True,
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(4)

    valid_results = [r for r in results if r.error_message is None]
    avg_score = sum(r.obtained_marks_10 for r in valid_results) / len(valid_results) if valid_results else 0.0
    max_score = max((r.obtained_marks_10 for r in valid_results), default=0.0)
    pass_count = sum(1 for r in valid_results if r.obtained_marks_10 >= pass_threshold)
    pass_rate = (pass_count / len(valid_results) * 100.0) if valid_results else 0.0

    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.cell(
        0,
        7,
        sanitize_pdf_text(
            f"Total Papers: {len(results)}   |   Class Average: {avg_score:.2f} / 10   |   "
            f"Highest Score: {max_score:.2f} / 10   |   Pass Rate (>={pass_threshold:.1f}): {pass_rate:.1f}%"
        ),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )
    pdf.ln(3)

    with pdf.table(
        col_widths=(18, 44, 24, 24, 26, 32, 22),
        text_align=("CENTER", "LEFT", "CENTER", "CENTER", "CENTER", "CENTER", "CENTER"),
        line_height=5.5,
        padding=2.0,
    ) as summary_table:
        hdr = summary_table.row()
        pdf.set_font("Helvetica", "B", 8.5)
        for col_name in (
            "Paper #",
            "Student Name",
            "Roll #",
            "Class",
            "Correct / Total",
            "Marks (Out of 10)",
            "Status",
        ):
            hdr.cell(sanitize_pdf_text(col_name))

        pdf.set_font("Helvetica", "", 8.5)
        for res in results:
            row = summary_table.row()
            if res.error_message:
                status_str = "Error"
                raw_str = "-"
                marks_str = "-"
            else:
                status_str = "Pass" if res.obtained_marks_10 >= pass_threshold else "Fail"
                raw_str = f"{res.correct_count} / {res.total_questions}"
                marks_str = f"{res.obtained_marks_10:.2f} / 10"

            row.cell(sanitize_pdf_text(f"Paper #{res.paper_number}"))
            row.cell(sanitize_pdf_text(res.student_name))
            row.cell(sanitize_pdf_text(res.roll_number))
            row.cell(sanitize_pdf_text(res.class_section))
            row.cell(sanitize_pdf_text(raw_str))
            row.cell(sanitize_pdf_text(marks_str))
            row.cell(sanitize_pdf_text(status_str))

    return bytes(pdf.output())


def build_summary_dataframe(
    results: List[PaperGradeResult],
    pass_threshold: float,
) -> pd.DataFrame:
    """Builds the consolidated Master Marksheet DataFrame for UI & CSV export."""
    rows: List[Dict[str, Any]] = []
    for res in results:
        if res.error_message:
            rows.append(
                {
                    "Paper #": f"Paper #{res.paper_number}",
                    "Student Name": res.student_name,
                    "Roll #": res.roll_number,
                    "Class": res.class_section,
                    "Correct / Total": "Error",
                    "Obtained Marks (Out of 10)": None,
                    "Status (Pass/Fail)": "Error",
                }
            )
        else:
            status = "Pass" if res.obtained_marks_10 >= pass_threshold else "Fail"
            rows.append(
                {
                    "Paper #": f"Paper #{res.paper_number}",
                    "Student Name": res.student_name,
                    "Roll #": res.roll_number,
                    "Class": res.class_section,
                    "Correct / Total": f"{res.correct_count} / {res.total_questions}",
                    "Obtained Marks (Out of 10)": res.obtained_marks_10,
                    "Status (Pass/Fail)": status,
                }
            )
    return pd.DataFrame(rows)


# ==============================================================================
# STREAMLIT APPLICATION UI & ORCHESTRATION
# ==============================================================================

def main() -> None:
    st.set_page_config(
        page_title="AI MCQ Exam Checker & Marksheet Generator",
        page_icon="📝",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    st.markdown(
        """
        <div class="hero-banner">
            <h1>AI MCQ Exam Checker &amp; Marksheet Generator</h1>
            <p>Batch-grade scanned MCQ papers &amp; PDFs with Gemini Vision OCR/OMR, deterministic 10-mark scaling, and one-click PDF marksheets.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Configuration")

        api_key = st.text_input(
            "Enter Your Gemini API Key",
            value="",
            type="password",
            placeholder="Paste your Gemini API key here...",
            help="Your key is used only for this session and is never stored or logged.",
        ).strip()

        if api_key:
            st.caption("API Key Status: **Provided**")
        else:
            st.caption("API Key Status: **Required** — Get a free key from Google AI Studio.")

        selected_model_label = st.selectbox(
            "Vision Model",
            options=list(VISION_MODELS.keys()) + ["Custom Model ID"],
            index=0,
        )
        if selected_model_label == "Custom Model ID":
            primary_model = st.text_input(
                "Enter Gemini Vision Model ID",
                value="gemini-3.5-flash-lite",
            ).strip()
        else:
            primary_model = VISION_MODELS[selected_model_label]

        fallback_model = (
            "gemini-3.8-flash"
            if primary_model != "gemini-3.8-flash"
            else "gemini-3.5-flash-lite"
        )

        st.divider()
        grading_mode = st.radio(
            "Grading Mode",
            options=["AI Auto-Solve", "Custom Answer Key"],
            index=0,
            help="AI Auto-Solve solves each MCQ automatically. Custom Answer Key overrides with your key.",
        )

        custom_key_map: Dict[int, str] = {}
        if grading_mode == "Custom Answer Key":
            raw_key_text = st.text_area(
                "Master Answer Key",
                placeholder="1:A, 2:C, 3:B, 4:D\n(or A, C, B, D)",
                height=110,
            )
            custom_key_map = parse_custom_answer_key(raw_key_text)
            if raw_key_text.strip():
                st.caption(f"Parsed {len(custom_key_map)} answer key entries.")

        pass_threshold = st.slider(
            "Pass Threshold (Out of 10)",
            min_value=1.0,
            max_value=10.0,
            value=5.0,
            step=0.5,
        )

    uploaded_files = st.file_uploader(
        "Upload Student MCQ Sheets (Images and/or Multi-Page PDFs)",
        type=["png", "jpg", "jpeg", "webp", "pdf"],
        accept_multiple_files=True,
        help="Each uploaded image or PDF page is automatically assigned Paper #1, Paper #2, etc.",
    )

    if not uploaded_files:
        st.info("Enter your Gemini API Key in the sidebar and upload one or more student MCQ images or PDFs to begin.")
        return

    with st.spinner("Preparing uploaded sheets..."):
        pages, warnings = ingest_uploaded_files(uploaded_files)

    for warn in warnings:
        st.warning(warn)

    if not pages:
        st.error("No valid pages could be extracted from the uploaded files.")
        return

    st.caption(f"Ready to grade **{len(pages)}** sequential paper(s) (`Paper #1` to `Paper #{len(pages)}`).")

    if st.button("Grade All Papers", type="primary", use_container_width=True):
        if not api_key:
            st.error("Please enter your Gemini API Key in the sidebar before grading.")
            return
        if grading_mode == "Custom Answer Key" and not custom_key_map:
            st.error("Custom Answer Key mode is selected, but no valid answer key was parsed.")
            return

        client = genai.Client(api_key=api_key)
        prompt = build_vision_prompt(grading_mode, custom_key_map)

        progress_bar = st.progress(0)
        status_text = st.empty()
        graded_results: List[PaperGradeResult] = []

        for idx, page in enumerate(pages, start=1):
            status_text.info(
                f"Processing **Paper #{page.paper_number} of {len(pages)}** "
                f"(`{page.source_filename}`, page {page.page_index})..."
            )
            try:
                raw_json, used_model = call_gemini_vision_with_retry(
                    client=client,
                    active_key=api_key,
                    primary_model=primary_model,
                    fallback_model=fallback_model,
                    jpeg_bytes=page.jpeg_bytes,
                    prompt=prompt,
                )
                result = evaluate_paper_deterministically(
                    page=page,
                    raw_json=raw_json,
                    grading_mode=grading_mode,
                    custom_key=custom_key_map,
                    model_used=used_model,
                )
            except Exception as exc:
                result = PaperGradeResult(
                    paper_number=page.paper_number,
                    source_filename=page.source_filename,
                    student_name="Not Mentioned",
                    roll_number="Not Mentioned",
                    class_section="Not Mentioned",
                    subject="Not Mentioned",
                    error_message=redact_secrets(exc, api_key),
                )

            graded_results.append(result)
            progress_bar.progress(idx / len(pages))

        status_text.success(f"Completed grading {len(graded_results)} paper(s).")
        st.session_state["graded_results"] = graded_results
        st.session_state["graded_pages"] = {p.paper_number: p.image for p in pages}

    results: Optional[List[PaperGradeResult]] = st.session_state.get("graded_results")
    if not results:
        return

    page_images: Dict[int, Image.Image] = st.session_state.get("graded_pages", {})
    valid_results = [r for r in results if r.error_message is None]

    avg_score = sum(r.obtained_marks_10 for r in valid_results) / len(valid_results) if valid_results else 0.0
    highest_score = max((r.obtained_marks_10 for r in valid_results), default=0.0)
    pass_count = sum(1 for r in valid_results if r.obtained_marks_10 >= pass_threshold)
    pass_rate = (pass_count / len(valid_results) * 100.0) if valid_results else 0.0

    st.subheader("Executive Summary")
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Total Papers Graded</div>'
        f'<div class="kpi-value">{len(results)}</div></div>',
        unsafe_allow_html=True,
    )
    k2.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Class Average (Out of 10)</div>'
        f'<div class="kpi-value">{avg_score:.2f} / 10</div></div>',
        unsafe_allow_html=True,
    )
    k3.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Highest Score</div>'
        f'<div class="kpi-value">{highest_score:.2f} / 10</div></div>',
        unsafe_allow_html=True,
    )
    k4.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Pass Rate (&ge; {pass_threshold:.1f})</div>'
        f'<div class="kpi-value">{pass_rate:.1f}%</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.subheader("Individual Student Paper Breakdowns")

    for res in results:
        is_pass = res.obtained_marks_10 >= pass_threshold and res.error_message is None
        score_badge = (
            f"{res.obtained_marks_10:.2f} / 10"
            if res.error_message is None
            else "Error"
        )
        expander_title = f"Paper #{res.paper_number}  —  {res.student_name}  |  Marks: {score_badge}"

        with st.expander(expander_title, expanded=True):
            if res.error_message:
                st.markdown(
                    f'<div class="error-card"><strong>Paper #{res.paper_number} ({res.source_filename}) could not be graded:</strong><br>{res.error_message}</div>',
                    unsafe_allow_html=True,
                )
                continue

            pill_cls = "score-pill-pass" if is_pass else "score-pill-fail"
            pill_status = "PASS" if is_pass else "FAIL"

            st.markdown(
                f"""
                <div class="student-meta-grid">
                    <div><div class="meta-item-label">Student Name</div><div class="meta-item-val">{res.student_name}</div></div>
                    <div><div class="meta-item-label">Roll Number</div><div class="meta-item-val">{res.roll_number}</div></div>
                    <div><div class="meta-item-label">Class / Section</div><div class="meta-item-val">{res.class_section}</div></div>
                    <div><div class="meta-item-label">Subject</div><div class="meta-item-val">{res.subject}</div></div>
                    <div><div class="meta-item-label">Assigned Paper</div><div class="meta-item-val">Paper #{res.paper_number}</div></div>
                    <div>
                        <div class="meta-item-label">Obtained Marks</div>
                        <div class="{pill_cls}">{res.obtained_marks_10:.2f} / 10 &bull; {pill_status} ({res.correct_count}/{res.total_questions})</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            breakdown_df = pd.DataFrame(
                [
                    {
                        "Q#": q.question_label,
                        "Question Snippet": q.question_snippet,
                        "Student Marked": q.student_marked,
                        "Correct Option": q.correct_option,
                        "Status": q.status,
                        "Explanation": q.explanation,
                    }
                    for q in res.questions
                ]
            )
            st.dataframe(breakdown_df, use_container_width=True, hide_index=True)

            if res.paper_number in page_images:
                with st.popover("View Scanned Sheet Image"):
                    st.image(
                        page_images[res.paper_number],
                        caption=f"Paper #{res.paper_number} ({res.source_filename})",
                        use_container_width=True,
                    )

    st.markdown("---")
    st.subheader("Consolidated Master Marksheet Summary")
    summary_df = build_summary_dataframe(results, pass_threshold)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    pdf_bytes = generate_pdf_report(results, pass_threshold)
    csv_bytes = summary_df.to_csv(index=False).encode("utf-8")

    dl_col1, dl_col2 = st.columns([2, 1])
    with dl_col1:
        st.download_button(
            label="Download Complete Structured PDF Report",
            data=pdf_bytes,
            file_name="AI_MCQ_Marksheet_Report.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            label="Download Summary CSV",
            data=csv_bytes,
            file_name="Master_Marksheet_Summary.csv",
            mime="text/csv",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()