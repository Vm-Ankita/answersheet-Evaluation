import json
import re
import math
import logging
import urllib.request
from google.genai import types
from utils.gemini_client import get_gemini_client, MODEL, generate_with_retry
from schemas.response import ExtractedQuestion, QuestionResult

logger = logging.getLogger("evaluation_service")

# ── Special answer flags ──────────────────────────────────────────────────────

OCR_ISSUES = {
    "UNREADABLE": "Handwriting unreadable",
    "IMAGE_QUALITY_POOR": "Image quality poor",
    "PAGE_CROPPED": "Page appears cropped or incomplete",
    "NOT_ATTEMPTED": "Question not attempted by student",
}


# ── Image downloader ──────────────────────────────────────────────────────────

def _download_image(url: str):
    if not url:
        return None
    try:
        logger.info(f"Downloading image: {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=10) as resp:
            image_bytes = resp.read()
            content_type = resp.headers.get("Content-Type", "image/png")
            mime = content_type.split(";")[0].strip()
            if mime not in ("image/png", "image/jpeg", "image/webp", "image/gif"):
                mime = "image/png"
            logger.info(f"Image downloaded: {len(image_bytes)} bytes, {mime}")
            return image_bytes, mime
    except Exception as e:
        logger.warning(f"Could not download image from {url}: {e}")
        return None


# ── Whole number scoring ──────────────────────────────────────────────────────

def _whole_score(score: float) -> float:
    return float(math.floor(score + 0.5))


def _clamp_score(score: float, marks: float) -> float:
    score = min(float(score), marks)
    score = max(0.0, score)
    return _whole_score(score)


def _clamp_confidence(confidence: float) -> float:
    return max(0.0, min(1.0, float(confidence)))


# ── Prompt builders ───────────────────────────────────────────────────────────

def build_eval_prompt_with_key(question: str, marks: float, answer_key: str, student_answer: str) -> str:
    return f"""
You are a fair and experienced university examiner evaluating a student's answer.

QUESTION:
{question}

TOTAL MARKS: {marks}

MODEL ANSWER / ANSWER KEY:
{answer_key}

STUDENT'S ANSWER:
{student_answer}

Evaluate the student's answer against the model answer. Be fair — award marks for correct concepts even if wording differs.

Return ONLY a valid JSON object (no markdown, no extra text):
{{
  "score": <whole number only, e.g. 5 not 5.5>,
  "feedback": "<brief constructive feedback, 1-2 sentences>",
  "missing_points": ["<point 1 the student missed>"],
  "confidence": <float between 0.0 and 1.0>
}}

Rules:
- score must be a WHOLE NUMBER between 0 and {marks}
- missing_points should be [] if answer is complete
- Return ONLY the JSON
"""


def build_eval_prompt_without_key(question: str, marks: float, student_answer: str) -> str:
    return f"""
You are a fair and experienced university examiner evaluating a student's answer.

QUESTION:
{question}

TOTAL MARKS: {marks}

STUDENT'S ANSWER:
{student_answer}

Use your subject knowledge to evaluate this answer fairly.

Return ONLY a valid JSON object (no markdown, no extra text):
{{
  "score": <whole number only, e.g. 5 not 5.5>,
  "feedback": "<brief constructive feedback, 1-2 sentences>",
  "missing_points": ["<important point the student missed>"],
  "confidence": <float between 0.0 and 1.0>
}}

Confidence guide:
- 0.90-1.00 = Very clear answer
- 0.70-0.89 = Mostly clear
- 0.50-0.69 = Some ambiguity
- 0.00-0.49 = Very unclear

Rules:
- score must be a WHOLE NUMBER between 0 and {marks}
- missing_points should be [] if answer is complete
- Return ONLY the JSON
"""


def build_eval_prompt_with_hint(question: str, marks: float, answer_hint: str, student_answer: str) -> str:
    return f"""
You are a fair and experienced university examiner evaluating a student's answer.

QUESTION:
{question}

TOTAL MARKS: {marks}

FACULTY MARKING HINTS / RUBRIC:
{answer_hint}

STUDENT'S ANSWER:
{student_answer}

Evaluate using the faculty's marking hints. Award partial marks fairly.

Return ONLY a valid JSON object (no markdown, no extra text):
{{
  "score": <whole number only, e.g. 5 not 5.5>,
  "feedback": "<brief constructive feedback, 1-2 sentences>",
  "missing_points": ["<point the student missed>"],
  "confidence": <float between 0.0 and 1.0>
}}

Rules:
- score must be a WHOLE NUMBER between 0 and {marks}
- missing_points should be [] if answer is complete
- Return ONLY the JSON
"""


def build_eval_prompt_with_image(question: str, marks: float, student_answer: str, answer_hint: str = "") -> str:
    hint_section = f"\nFACULTY MARKING HINTS:\n{answer_hint}\n" if answer_hint else ""
    return f"""
You are a fair and experienced university examiner evaluating a student's answer.

QUESTION:
{question}

NOTE: The question includes a diagram/image/table shown above. Use it to evaluate accurately.

TOTAL MARKS: {marks}
{hint_section}
STUDENT'S ANSWER:
{student_answer}

Return ONLY a valid JSON object (no markdown, no extra text):
{{
  "score": <whole number only, e.g. 5 not 5.5>,
  "feedback": "<brief constructive feedback, 1-2 sentences>",
  "missing_points": ["<point the student missed>"],
  "confidence": <float between 0.0 and 1.0>
}}

Rules:
- score must be a WHOLE NUMBER between 0 and {marks}
- missing_points should be [] if answer is complete
- Return ONLY the JSON
"""


def build_batch_eval_prompt(items: list[dict]) -> str:
    blocks = []
    for item in items:
        block = f"""
─────────────────────────────
QUESTION ID: {item['question_no']}
QUESTION TEXT: {item['question']}
TOTAL MARKS: {item['marks']}
"""
        if item.get("answer_key"):
            block += f"MODEL ANSWER / ANSWER KEY:\n{item['answer_key']}\n"
        elif item.get("answer_hint"):
            block += f"FACULTY MARKING HINTS / RUBRIC:\n{item['answer_hint']}\n"

        block += f"STUDENT'S ANSWER:\n{item['student_answer']}\n"
        blocks.append(block)

    all_blocks_text = "\n".join(blocks)
    question_ids_str = ", ".join(item["question_no"] for item in items)

    return f"""
You are a fair and experienced university examiner evaluating MULTIPLE student answers in one pass.

Below are several independent questions with marks, optional hints, and student answers. Evaluate EACH separately and fairly.

{all_blocks_text}
─────────────────────────────

Return ONLY a single valid JSON object (no markdown, no extra text) with one key per QUESTION ID:
{{
  "{items[0]['question_no']}": {{
    "score": <whole number>,
    "feedback": "...",
    "missing_points": [],
    "confidence": 0.9
  }}
}}

The QUESTION IDs to evaluate: {question_ids_str}

Rules:
- score must be a WHOLE NUMBER between 0 and that question's TOTAL MARKS
- missing_points should be [] if answer is complete
- Every QUESTION ID must appear exactly once as a key in the response
- Return ONLY the JSON
"""


# ── Confidence thresholds ─────────────────────────────────────────────────────

HIGH_CONFIDENCE = 0.85
LOW_CONFIDENCE = 0.60


def determine_review(confidence: float) -> tuple[bool, str | None]:
    if confidence >= HIGH_CONFIDENCE:
        return False, None
    elif confidence >= LOW_CONFIDENCE:
        return True, "Low confidence in evaluation"
    else:
        return True, "Very low confidence — manual review required"


def _apply_mapping_confidence_penalty(
    review_required: bool, review_reason: str | None, mapping_confidence: float
) -> tuple[bool, str | None]:
    if mapping_confidence < 0.70 and not review_required:
        return True, f"Low answer-mapping confidence ({mapping_confidence:.0%}) — verify answer belongs to this question"
    elif mapping_confidence < 0.70 and review_required:
        return review_required, (review_reason or "") + f" | Low mapping confidence ({mapping_confidence:.0%})"
    return review_required, review_reason


def _build_result_from_json(
    question: ExtractedQuestion,
    result_data: dict,
    mapping_confidence: float,
    answer_pages: list[int],
) -> QuestionResult:
    score = _clamp_score(result_data.get("score", 0), question.marks)
    confidence = _clamp_confidence(result_data.get("confidence", 0.5))
    review_required, review_reason = determine_review(confidence)
    review_required, review_reason = _apply_mapping_confidence_penalty(
        review_required, review_reason, mapping_confidence
    )

    logger.info(
        f"{question.question_no} (id={question.question_id}): "
        f"score={score}/{question.marks} confidence={confidence:.2f} review={review_required}"
    )

    return QuestionResult(
        question_id=question.question_id,          # ERP uniqueid
        question_no=question.question_no,
        question_text=question.question if question.question.strip() else "",
        score=score,
        out_of=question.marks,
        feedback=result_data.get("feedback", ""),
        missing_points=result_data.get("missing_points", []),
        confidence=round(confidence, 2),
        mapping_confidence=round(mapping_confidence, 2),
        answer_pages=answer_pages or [],
        review_required=review_required,
        review_reason=review_reason,
    )


def _ocr_issue_result(
    question: ExtractedQuestion,
    student_answer: str,
    mapping_confidence: float,
    answer_pages: list[int],
) -> QuestionResult:
    reason = OCR_ISSUES[student_answer]
    logger.info(f"{question.question_no}: OCR flag = {student_answer}")
    if student_answer == "NOT_ATTEMPTED":
        return QuestionResult(
            question_id=question.question_id,      # ERP uniqueid
            question_no=question.question_no,
            question_text=question.question if question.question.strip() else "",
            score=0,
            out_of=question.marks,
            feedback="Student did not attempt this question.",
            missing_points=[],
            confidence=1.0,
            mapping_confidence=round(mapping_confidence, 2),
            answer_pages=answer_pages or [],
            review_required=False,
            review_reason=None,
        )
    return QuestionResult(
        question_id=question.question_id,          # ERP uniqueid
        question_no=question.question_no,
        question_text=question.question if question.question.strip() else "",
        score=0,
        out_of=question.marks,
        feedback=f"Could not evaluate: {reason}",
        missing_points=[],
        confidence=0.0,
        mapping_confidence=round(mapping_confidence, 2),
        answer_pages=answer_pages or [],
        review_required=True,
        review_reason=reason,
    )


# ── Single-question evaluation (image questions only) ─────────────────────────

def evaluate_single_question(
    question: ExtractedQuestion,
    student_answer: str,
    answer_key: str | None = None,
    mapping_confidence: float = 1.0,
    answer_pages: list[int] | None = None,
) -> QuestionResult:

    logger.info(
        f"Evaluating {question.question_no} (id={question.question_id}) single-call | "
        f"marks={question.marks} | has_image={bool(question.question_image_url)}"
    )

    if student_answer in OCR_ISSUES:
        return _ocr_issue_result(question, student_answer, mapping_confidence, answer_pages or [])

    question_image_data = None
    if question.question_image_url:
        question_image_data = _download_image(question.question_image_url)
        if not question_image_data:
            logger.warning(f"{question.question_no}: Image download failed — evaluating without it.")

    hint_image_data = None
    if question.answer_hint_image_url and not answer_key:
        hint_image_data = _download_image(question.answer_hint_image_url)

    contents = []

    if question_image_data:
        img_bytes, img_mime = question_image_data
        contents.append(types.Part.from_bytes(data=img_bytes, mime_type=img_mime))
        prompt = build_eval_prompt_with_image(
            question=question.question,
            marks=question.marks,
            student_answer=student_answer,
            answer_hint=question.answer_hint or "",
        )
        logger.info(f"{question.question_no}: prompt=WITH_IMAGE")

    elif answer_key:
        prompt = build_eval_prompt_with_key(
            question=question.question,
            marks=question.marks,
            answer_key=answer_key,
            student_answer=student_answer,
        )
        logger.info(f"{question.question_no}: prompt=WITH_ANSWER_KEY")

    elif question.answer_hint:
        if hint_image_data:
            hint_bytes, hint_mime = hint_image_data
            contents.append(types.Part.from_bytes(data=hint_bytes, mime_type=hint_mime))
        prompt = build_eval_prompt_with_hint(
            question=question.question,
            marks=question.marks,
            answer_hint=question.answer_hint,
            student_answer=student_answer,
        )
        logger.info(f"{question.question_no}: prompt=WITH_HINT")

    else:
        prompt = build_eval_prompt_without_key(
            question=question.question,
            marks=question.marks,
            student_answer=student_answer,
        )
        logger.info(f"{question.question_no}: prompt=WITHOUT_KEY")

    contents.append(types.Part.from_text(text=prompt))

    try:
        client = get_gemini_client()
        response = generate_with_retry(client, MODEL, contents)
    except Exception as e:
        logger.error(f"{question.question_no}: Gemini call failed — {str(e)}")
        raise

    raw_text = response.text.strip()
    raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
    raw_text = re.sub(r"\s*```$", "", raw_text)

    try:
        result_data = json.loads(raw_text)
    except json.JSONDecodeError:
        logger.error(f"{question.question_no}: JSON parse failed. Raw: {raw_text[:200]}")
        raise

    return _build_result_from_json(question, result_data, mapping_confidence, answer_pages or [])


# ── Batch evaluation (text-only questions, 1 Gemini call) ────────────────────

def evaluate_questions_batch(
    questions: list[ExtractedQuestion],
    student_answers: dict[str, dict],
    answer_keys: dict[str, str] | None = None,
) -> list[QuestionResult]:
    answer_keys = answer_keys or {}
    items = []
    meta = {}
    immediate_results = []

    for q in questions:
        answer_data = student_answers.get(
            q.question_no,
            {"answer": "NOT_ATTEMPTED", "pages": [], "mapping_confidence": 1.0}
        )
        student_answer = answer_data.get("answer", "NOT_ATTEMPTED")
        mapping_confidence = float(answer_data.get("mapping_confidence", 1.0))
        answer_pages = answer_data.get("pages", [])

        if student_answer in OCR_ISSUES:
            immediate_results.append(
                _ocr_issue_result(q, student_answer, mapping_confidence, answer_pages)
            )
            continue

        answer_key = answer_keys.get(q.question_no)
        items.append({
            "question_no": q.question_no,
            "question": q.question,
            "marks": q.marks,
            "student_answer": student_answer,
            "answer_key": answer_key,
            "answer_hint": q.answer_hint,
        })
        meta[q.question_no] = (q, mapping_confidence, answer_pages)

    if not items:
        return immediate_results

    logger.info(f"Batch-evaluating {len(items)} text-only question(s) in a single Gemini call.")
    prompt = build_batch_eval_prompt(items)

    client = get_gemini_client()
    try:
        response = generate_with_retry(client, MODEL, [types.Part.from_text(text=prompt)])
    except Exception as e:
        logger.error(f"Batch Gemini call failed — {str(e)}")
        raise

    raw_text = response.text.strip()
    raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
    raw_text = re.sub(r"\s*```$", "", raw_text)

    try:
        batch_result = json.loads(raw_text)
    except json.JSONDecodeError:
        logger.error(f"Batch JSON parse failed. Raw: {raw_text[:300]}")
        raise

    batch_results = []
    for q_no, (question, mapping_confidence, answer_pages) in meta.items():
        result_data = batch_result.get(q_no)
        if result_data is None:
            logger.warning(f"{q_no}: missing from batch response — flagging for review.")
            batch_results.append(QuestionResult(
                question_id=question.question_id,  # ERP uniqueid
                question_no=question.question_no,
                question_text=question.question if question.question.strip() else "",
                score=0,
                out_of=question.marks,
                feedback="Automated evaluation did not return a result for this question.",
                missing_points=[],
                confidence=0.0,
                mapping_confidence=round(mapping_confidence, 2),
                answer_pages=answer_pages or [],
                review_required=True,
                review_reason="Missing from batch evaluation response",
            ))
            continue

        batch_results.append(
            _build_result_from_json(question, result_data, mapping_confidence, answer_pages)
        )

    logger.info(f"Batch complete. {len(batch_results)} question(s) scored in 1 call.")
    return immediate_results + batch_results


# ── Top-level entry point ─────────────────────────────────────────────────────

def evaluate_all_questions(
    questions: list[ExtractedQuestion],
    student_answers: dict[str, dict],
    answer_keys: dict[str, str] | None = None,
) -> list[QuestionResult]:
    """
    Text-only questions → 1 batched Gemini call.
    Image questions     → 1 Gemini call each (image must be attached per-call).
    """
    logger.info(f"Starting evaluation of {len(questions)} questions.")

    image_questions = [q for q in questions if q.question_image_url]
    text_questions = [q for q in questions if not q.question_image_url]

    results: list[QuestionResult] = []

    if text_questions:
        results.extend(
            evaluate_questions_batch(
                questions=text_questions,
                student_answers=student_answers,
                answer_keys=answer_keys,
            )
        )

    for q in image_questions:
        answer_data = student_answers.get(
            q.question_no,
            {"answer": "NOT_ATTEMPTED", "pages": [], "mapping_confidence": 1.0}
        )
        result = evaluate_single_question(
            question=q,
            student_answer=answer_data.get("answer", "NOT_ATTEMPTED"),
            answer_key=answer_keys.get(q.question_no) if answer_keys else None,
            mapping_confidence=float(answer_data.get("mapping_confidence", 1.0)),
            answer_pages=answer_data.get("pages", []),
        )
        results.append(result)

    logger.info(f"Evaluation complete. {len(results)} questions evaluated.")
    return results