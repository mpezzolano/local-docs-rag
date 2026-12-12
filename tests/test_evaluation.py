from pathlib import Path

import pytest

from local_docs_rag.evaluation import (
    first_hit_rank,
    hit_rate,
    load_questions,
    mean_reciprocal_rank,
    percentile_ms,
)


def test_first_hit_rank():
    assert first_hit_rank(["a", "b", "c"], ["c", "b"]) == 2
    assert first_hit_rank(["a", "b"], ["z"]) is None


def test_hit_rate_and_mrr():
    ranks = [1, 3, None, 2]
    assert hit_rate(ranks, 1) == 0.25
    assert hit_rate(ranks, 3) == 0.75
    assert mean_reciprocal_rank(ranks) == pytest.approx((1 + 1 / 3 + 0 + 1 / 2) / 4)
    assert hit_rate([], 4) == 0.0 and mean_reciprocal_rank([]) == 0.0


def test_percentile_ms():
    assert percentile_ms([0.1, 0.2, 0.3], 50) == pytest.approx(200)


def test_load_questions(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text(
        '{"question": "q1", "expected_sources": ["a.md"], "reference_answer": "r"}\n'
        "\n"
        '{"question": "q2", "expected_sources": []}\n'
    )
    q1, q2 = load_questions(path)
    assert q1.expected_sources == ("a.md",) and q1.in_scope
    assert not q2.in_scope


def test_load_questions_reports_bad_line(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text('{"question": "missing sources"}\n')
    with pytest.raises(ValueError, match=":1:"):
        load_questions(path)


def test_real_eval_set_is_valid():
    questions = load_questions(Path(__file__).parents[1] / "evals" / "questions.jsonl")
    assert len(questions) >= 20
