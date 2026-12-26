
import sqlite3

import pytest

from src.backend.qna_manager import QnAManager


@pytest.fixture
def qna_manager():
    """Create an isolated in-memory Q&A database for each test."""
    connection = sqlite3.connect(":memory:")
    manager = QnAManager(connection)

    yield manager

    connection.close()


def test_add_qna_successfully(qna_manager):
    result = qna_manager.add(
        "Python",
        "What is Python?",
        "Python is a programming language.",
    )

    assert result is True

    records = qna_manager.get("Python")

    assert len(records) == 1
    assert records[0]["article_title"] == "Python"
    assert records[0]["question"] == "What is Python?"
    assert records[0]["answer"] == "Python is a programming language."


def test_add_strips_whitespace(qna_manager):
    qna_manager.add(
        "  Python  ",
        "  What is Python?  ",
        "  A programming language.  ",
    )

    record = qna_manager.get()[0]

    assert record["article_title"] == "Python"
    assert record["question"] == "What is Python?"
    assert record["answer"] == "A programming language."


def test_add_rejects_empty_fields(qna_manager):
    invalid_records = [
        ("", "Question", "Answer"),
        ("Python", "", "Answer"),
        ("Python", "Question", ""),
        (None, "Question", "Answer"),
    ]

    for article, question, answer in invalid_records:
        with pytest.raises(ValueError):
            qna_manager.add(article, question, answer)


def test_duplicate_qna_is_not_inserted(qna_manager):
    record = ("Python", "What is Python?", "A programming language.")

    assert qna_manager.add(*record) is True
    assert qna_manager.add(*record) is False

    assert len(qna_manager.get()) == 1


def test_get_filters_by_article_case_insensitively(qna_manager):
    qna_manager.add("Python", "Question 1", "Answer 1")
    qna_manager.add("Java", "Question 2", "Answer 2")

    records = qna_manager.get("python")

    assert len(records) == 1
    assert records[0]["article_title"] == "Python"


def test_get_returns_all_records_newest_first(qna_manager):
    qna_manager.add("Python", "Question 1", "Answer 1")
    qna_manager.add("Java", "Question 2", "Answer 2")

    records = qna_manager.get()

    assert len(records) == 2
    assert records[0]["question"] == "Question 2"
    assert records[1]["question"] == "Question 1"


def test_delete_qna_successfully(qna_manager):
    qna_manager.add("Python", "Question", "Answer")

    record_id = qna_manager.get()[0]["id"]

    assert qna_manager.delete(record_id) is True
    assert qna_manager.get() == []


def test_delete_nonexistent_record(qna_manager):
    assert qna_manager.delete(999) is False


@pytest.mark.parametrize("invalid_id", [0, -1, "1", None, True])
def test_delete_rejects_invalid_id(qna_manager, invalid_id):
    with pytest.raises(ValueError):
        qna_manager.delete(invalid_id)
