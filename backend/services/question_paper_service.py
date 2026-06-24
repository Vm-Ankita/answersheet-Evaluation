import json
import re
from google.genai import types
from utils.gemini_client import get_gemini_client, MODEL, generate_with_retry
from utils.file_helper import get_mime_type
from schemas.response import ExtractedQuestion


QUESTION_EXTRACTION_PROMPT = """
You are an expert at reading question papers.

Carefully read the provided question paper and extract ALL questions with their marks.

Return ONLY a valid JSON object in this exact format (no markdown, no extra text):
{
  "questions": [
    {"question_no": "Q1", "question": "Full question text here", "marks": 5},
    {"question_no": "Q2", "question": "Full question text here", "marks": 10}
  ]
}

Rules:
- Extract every question, including sub-questions (Q1a, Q1b, etc.)
- Include exact marks for each question
- Return ONLY the JSON, nothing else
"""


def extract_questions(file_path: str) -> list[ExtractedQuestion]:
    client = get_gemini_client()

    with open(file_path, "rb") as f:
        file_bytes = f.read()

    mime_type = get_mime_type(file_path)

    response = generate_with_retry(
        client, MODEL,
        contents=[
            types.Part.from_bytes(data=file_bytes, mime_type=mime_type),
            types.Part.from_text(text=QUESTION_EXTRACTION_PROMPT),
        ],
    )

    raw_text = response.text.strip()
    raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
    raw_text = re.sub(r"\s*```$", "", raw_text)

    data = json.loads(raw_text)
    return [ExtractedQuestion(**q) for q in data.get("questions", [])]