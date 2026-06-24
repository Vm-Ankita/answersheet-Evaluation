'''import json
import re
from google.genai import types
from utils.gemini_client import get_gemini_client, MODEL, generate_with_retry
from utils.file_helper import get_mime_type


def build_answer_extraction_prompt(questions: list[dict]) -> str:
    question_list_text = "\n".join(
        f'- {q["question_no"]}: {q["question"][:120]}{"..." if len(q["question"]) > 120 else ""}'
        for q in questions
    )
    question_nos_str = ", ".join(q["question_no"] for q in questions)

    return f"""
You are an expert at reading handwritten student answer sheets.

The exam has the following questions:
{question_list_text}

Carefully read the ENTIRE answer sheet (all pages) and extract the answer written for each question.

IMPORTANT RULES FOR MULTI-PAGE ANSWERS:
- An answer may continue across multiple pages. Keep it attached to the same question.
- Do NOT split an answer just because of a page break.
- If the student does not write question numbers, use context/order to infer.
- If unsure which question an answer belongs to, assign best guess and lower mapping_confidence.

Return ONLY a valid JSON object (no markdown, no extra text):
{{
  "Q1-A": {{
    "answer": "Student's full answer text",
    "pages": [1],
    "mapping_confidence": 0.95
  }}
}}

The question numbers to extract are: {question_nos_str}

Mapping confidence guide:
- 0.90-1.00 = Student clearly wrote the question number
- 0.70-0.89 = Inferred from context, confident
- 0.50-0.69 = Ambiguous
- 0.00-0.49 = Very uncertain

Special answer values:
- "UNREADABLE"          → completely illegible
- "IMAGE_QUALITY_POOR"  → too blurry to read
- "PAGE_CROPPED"        → answer cut off
- "NOT_ATTEMPTED"       → question skipped

Return ONLY the JSON, nothing else.
"""


def extract_answers(file_path: str, questions: list[dict]) -> dict[str, dict]:
    client = get_gemini_client()

    with open(file_path, "rb") as f:
        file_bytes = f.read()

    mime_type = get_mime_type(file_path)
    prompt = build_answer_extraction_prompt(questions)

    response = generate_with_retry(
        client, MODEL,
        contents=[
            types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
            types.Part.from_text(text=prompt),
        ],
    )

    raw_text = response.text.strip()
    raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
    raw_text = re.sub(r"\s*```$", "", raw_text)

    result = json.loads(raw_text)

    normalised = {}
    for q_no, val in result.items():
        if isinstance(val, str):
            normalised[q_no] = {"answer": val, "pages": [], "mapping_confidence": 0.7}
        else:
            normalised[q_no] = {
                "answer": val.get("answer", "NOT_ATTEMPTED"),
                "pages": val.get("pages", []),
                "mapping_confidence": float(val.get("mapping_confidence", 0.7)),
            }

    return normalised'''






import json
import re
import logging
from google.genai import types
from utils.gemini_client import get_gemini_client, MODEL, generate_with_retry
from utils.file_helper import get_mime_type

logger = logging.getLogger("answer_sheet_service")


def build_answer_extraction_prompt(questions: list[dict]) -> str:
    question_list_text = "\n".join(
        f'- {q["question_no"]}: {q["question"][:120]}{"..." if len(q["question"]) > 120 else ""}'
        for q in questions
    )
    question_nos_str = ", ".join(q["question_no"] for q in questions)

    return f"""
You are an expert at reading handwritten student answer sheets.

The exam has the following questions:
{question_list_text}

Carefully read the ENTIRE answer sheet (all pages) and extract the answer written for each question.

IMPORTANT RULES FOR MULTI-PAGE ANSWERS:
- An answer may continue across multiple pages. Keep it attached to the same question.
- Do NOT split an answer just because of a page break.
- If the student does not write question numbers, use context/order to infer.
- If unsure which question an answer belongs to, assign best guess and lower mapping_confidence.

Return ONLY a valid JSON object (no markdown, no extra text):
{{
  "Q1-A": {{
    "answer": "Student's full answer text",
    "pages": [1],
    "mapping_confidence": 0.95
  }}
}}

The question numbers to extract are: {question_nos_str}

Mapping confidence guide:
- 0.90-1.00 = Student clearly wrote the question number
- 0.70-0.89 = Inferred from context, confident
- 0.50-0.69 = Ambiguous
- 0.00-0.49 = Very uncertain

Special answer values:
- "UNREADABLE"          → completely illegible
- "IMAGE_QUALITY_POOR"  → too blurry to read
- "PAGE_CROPPED"        → answer cut off
- "NOT_ATTEMPTED"       → question skipped

Return ONLY the JSON, nothing else.
"""


def extract_answers(file_path: str, questions: list[dict]) -> dict[str, dict]:
    logger.info(f"Extracting answers from: {file_path} for {len(questions)} questions.")
    client = get_gemini_client()

    with open(file_path, "rb") as f:
        file_bytes = f.read()
    logger.info(f"Answer sheet loaded: {len(file_bytes)} bytes.")

    mime_type = get_mime_type(file_path)
    prompt = build_answer_extraction_prompt(questions)

    try:
        response = generate_with_retry(
            client, MODEL,
            contents=[
                types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
                types.Part.from_text(text=prompt),
            ],
        )
    except Exception as e:
        logger.error(f"Answer extraction failed: {e}")
        raise

    raw_text = response.text.strip()
    raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
    raw_text = re.sub(r"\s*```$", "", raw_text)

    try:
        result = json.loads(raw_text)
    except json.JSONDecodeError as e:
        logger.error(f"Failed to parse answer extraction response. Raw: {raw_text[:300]}")
        raise

    normalised = {}
    for q_no, val in result.items():
        if isinstance(val, str):
            normalised[q_no] = {"answer": val, "pages": [], "mapping_confidence": 0.7}
        else:
            normalised[q_no] = {
                "answer": val.get("answer", "NOT_ATTEMPTED"),
                "pages": val.get("pages", []),
                "mapping_confidence": float(val.get("mapping_confidence", 0.7)),
            }

    logger.info(f"Answers extracted for: {list(normalised.keys())}")
    return normalised