from pathlib import Path

import pytest

from local_docs_rag.evaluation import (
    ANSWERABLE,
    NEAR_MISS,
    OFF_TOPIC,
    count_above,
    first_hit_rank,
    hit_rate,
    load_questions,
    mean_reciprocal_rank,
    percentile_ms,
    score_summary,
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


def test_unlabelled_rows_keep_old_meaning(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text(
        '{"question": "a", "expected_sources": ["x.md"]}\n'
        '{"question": "b", "expected_sources": []}\n'
    )
    answerable, off = load_questions(path)
    assert answerable.answerable and answerable.kind == ANSWERABLE and answerable.in_scope
    assert not off.answerable and off.kind == OFF_TOPIC


def test_labelled_near_miss_is_loaded(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text(
        '{"question": "c", "expected_sources": [], "answerable": false, "kind": "near_miss"}\n'
    )
    (q,) = load_questions(path)
    assert not q.answerable and q.kind == NEAR_MISS


def test_answerable_without_sources_is_rejected(tmp_path):
    path = tmp_path / "q.jsonl"
    path.write_text('{"question": "d", "expected_sources": [], "answerable": true}\n')
    with pytest.raises(ValueError, match="needs expected_sources"):
        load_questions(path)


def test_score_summary_and_count_above():
    assert score_summary([]) is None
    summary = score_summary([0.7, 0.8, 0.9])
    assert summary == {"min": 0.7, "median": 0.8, "max": 0.9}
    assert count_above([0.5, 0.79, 0.85], 0.78) == 2


def test_real_set_has_labelled_kinds():
    questions = load_questions(Path(__file__).parents[1] / "evals" / "questions.jsonl")
    kinds = [q.kind for q in questions]
    assert kinds.count(ANSWERABLE) == 32
    assert kinds.count(NEAR_MISS) == 14
    assert kinds.count(OFF_TOPIC) == 3
