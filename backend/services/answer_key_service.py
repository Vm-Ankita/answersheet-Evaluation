import json
import re
from google.genai import types
from utils.gemini_client import get_gemini_client, MODEL, generate_with_retry
from utils.file_helper import get_mime_type


def build_answer_key_prompt(question_nos: list[str]) -> str:
    q_list = ", ".join(question_nos)
    return f"""
You are reading a model answer key / marking scheme.

The question numbers are: {q_list}

Extract the model answer for each question from this document.

Return ONLY a valid JSON object in this exact format (no markdown, no extra text):
{{
  "Q1": "Complete model answer for Q1 including all key points",
  "Q2": "Complete model answer for Q2 including all key points"
}}

Rules:
- Include ALL key points, definitions, steps, and marking criteria
- Return ONLY the JSON, nothing else
"""


def extract_answer_key(file_path: str, question_nos: list[str]) -> dict[str, str]:
    client = get_gemini_client()

    with open(file_path, "rb") as f:
        file_bytes = f.read()

    mime_type = get_mime_type(file_path)
    prompt = build_answer_key_prompt(question_nos)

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
    return json.loads(raw_text)