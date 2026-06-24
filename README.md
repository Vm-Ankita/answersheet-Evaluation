# AI Answer Sheet Evaluator

Automatically evaluate handwritten student answer sheets using **Google Gemini AI**.

---

## Project Structure

```
backend/
├── main.py                          # FastAPI app entry point
├── requirements.txt
├── .env.example                     # Copy to .env and add your API key
│
├── routers/
│   └── evaluate.py                  # POST /api/evaluate endpoint
│
├── services/
│   ├── question_paper_service.py    # Extract questions from question paper
│   ├── answer_sheet_service.py      # Extract student answers (OCR)
│   ├── answer_key_service.py        # Extract model answers (optional)
│   ├── evaluation_service.py        # Evaluate each question with AI
│   └── result_service.py            # Aggregate final result
│
├── schemas/
│   └── response.py                  # Pydantic models
│
├── utils/
│   ├── gemini_client.py             # Gemini client setup
│   └── file_helper.py               # File utilities
│
└── uploads/                         # Temporary file storage (auto-cleaned)
    ├── questions/
    ├── answers/
    └── keys/
```

---

## Setup

### 1. Get Gemini API Key
Go to https://aistudio.google.com/ and create an API key.

### 2. Configure Environment
```bash
cd backend
cp .env.example .env
# Edit .env and set your GEMINI_API_KEY
```

### 3. Install Dependencies
```bash
cd backend
pip install -r requirements.txt
```

### 4. Run the Server
```bash
cd backend
uvicorn main:app --reload --port 8000
```

### 5. Open API Docs
Visit: http://localhost:8000/docs

---

## API

### `POST /api/evaluate`

**Form Data:**
| Field | Type | Required | Description |
|-------|------|----------|-------------|
| question_paper | File | ✅ Yes | Question paper (PDF/PNG/JPG) |
| answer_sheet | File | ✅ Yes | Student's answer sheet (PDF/PNG/JPG) |
| answer_key | File | ❌ Optional | Model answer key (PDF/PNG/JPG) |

**Supported Formats:** PDF, PNG, JPG, JPEG, WEBP

---

## Sample Response

```json
{
  "total_score": 68,
  "total_marks": 80,
  "percentage": 85.0,
  "question_wise_results": [
    {
      "question_no": "Q1",
      "question_text": "Define DBMS",
      "score": 4,
      "out_of": 5,
      "feedback": "Definition is correct but examples were missing.",
      "missing_points": ["Real-world examples of DBMS"],
      "confidence": 0.94,
      "review_required": false,
      "review_reason": null
    },
    {
      "question_no": "Q2",
      "question_text": "Explain Normalization with examples",
      "score": 8,
      "out_of": 10,
      "feedback": "Good explanation of 1NF and 2NF. 3NF not covered.",
      "missing_points": ["Third Normal Form (3NF)", "BCNF"],
      "confidence": 0.55,
      "review_required": true,
      "review_reason": "Low confidence in evaluation"
    }
  ],
  "faculty_review_required": true,
  "review_questions": [
    {
      "question_no": "Q2",
      "reason": "Low confidence in evaluation"
    }
  ]
}
```

---

## Review Logic

| Confidence | Status | Action |
|-----------|--------|--------|
| ≥ 85% | ✅ Auto Approved | No review needed |
| 60–85% | ⚠️ Review Suggested | Soft flag |
| < 60% | 🔴 Review Required | Faculty must check |
| Unreadable | 🔴 Review Required | OCR could not read |
| Page Cropped | 🔴 Review Required | Incomplete content |

---

## Test with curl

```bash
curl -X POST http://localhost:8000/api/evaluate \
  -F "question_paper=@question_paper.pdf" \
  -F "answer_sheet=@student_answer.pdf" \
  -F "answer_key=@answer_key.pdf"
```

Without answer key:
```bash
curl -X POST http://localhost:8000/api/evaluate \
  -F "question_paper=@question_paper.pdf" \
  -F "answer_sheet=@student_answer.pdf"
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Backend | FastAPI |
| AI Model | Google Gemini 2.5 Flash |
| OCR | Gemini Vision (built-in) |
| File Handling | Python multipart |
| Validation | Pydantic v2 |
