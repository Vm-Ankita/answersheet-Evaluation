from schemas.response import QuestionResult, ReviewQuestion, EvaluationResponse, SectionRule

NOT_ATTEMPTED_FEEDBACK = "Student did not attempt this question."


def build_final_result(
    question_results: list[QuestionResult],
    section_rules: list[SectionRule] | None = None,
) -> EvaluationResponse:
    """
    Aggregate results. Respects 'attempt any N' section rules for total_marks.
    """

    if section_rules:
        total_score = 0.0
        total_marks = 0.0

        for rule in section_rules:
            section_prefix = rule.section
            attempt_any = rule.attempt_any

            section_results = [
                r for r in question_results
                if r.question_no.startswith(section_prefix + "-")
            ]

            attempted = [
                r for r in section_results
                if r.feedback != NOT_ATTEMPTED_FEEDBACK
            ]

            counted = sorted(attempted, key=lambda r: r.score, reverse=True)[:attempt_any]

            for r in counted:
                total_score += r.score
                total_marks += r.out_of

    else:
        total_score = sum(r.score for r in question_results)
        total_marks = sum(r.out_of for r in question_results)

    percentage = round((total_score / total_marks * 100), 2) if total_marks > 0 else 0.0

    review_questions = [
        ReviewQuestion(
            question_id=r.question_id,     # ERP uniqueid
            question_no=r.question_no,
            reason=r.review_reason or "Review required",
        )
        for r in question_results
        if r.review_required
    ]

    return EvaluationResponse(
        total_score=round(total_score),
        total_marks=total_marks,
        percentage=percentage,
        question_wise_results=question_results,
        faculty_review_required=len(review_questions) > 0,
        review_questions=review_questions,
        section_rules=section_rules or [],
    )