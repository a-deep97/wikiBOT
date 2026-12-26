
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.backend.supabase_qna_manager import SupabaseQnAManager


@pytest.fixture
def setup_manager():
    client = MagicMock()
    query = MagicMock()

    for method in ("select", "insert", "delete", "eq", "ilike", "limit", "order"):
        getattr(query, method).return_value = query

    client.table.return_value = query

    manager = SupabaseQnAManager(client, "user-123")
    return manager, client, query


def test_add_qna_successfully(setup_manager):
    manager, client, query = setup_manager
    query.execute.side_effect = [
        SimpleNamespace(data=[]),
        SimpleNamespace(data=[{"id": "qna-1"}]),
    ]

    result = manager.add("Python", "What is Python?", "A language.")

    assert result is True
    client.table.assert_any_call("qna")
    query.insert.assert_called_once_with({
        "user_id": "user-123",
        "article_title": "Python",
        "question": "What is Python?",
        "answer": "A language.",
    })


def test_add_does_not_insert_duplicate(setup_manager):
    manager, client, query = setup_manager
    query.execute.return_value = SimpleNamespace(data=[{"id": "existing"}])

    result = manager.add("Python", "What is Python?", "A language.")

    assert result is False
    query.insert.assert_not_called()


def test_add_strips_whitespace(setup_manager):
    manager, client, query = setup_manager
    query.execute.side_effect = [
        SimpleNamespace(data=[]),
        SimpleNamespace(data=[{"id": "qna-1"}]),
    ]

    manager.add(" Python ", " Question ", " Answer ")

    query.insert.assert_called_once_with({
        "user_id": "user-123",
        "article_title": "Python",
        "question": "Question",
        "answer": "Answer",
    })


@pytest.mark.parametrize(
    "article, question, answer",
    [
        ("", "Question", "Answer"),
        ("Python", "", "Answer"),
        ("Python", "Question", ""),
        (None, "Question", "Answer"),
    ],
)
def test_add_rejects_missing_fields(setup_manager, article, question, answer):
    manager, _, query = setup_manager

    with pytest.raises(ValueError):
        manager.add(article, question, answer)

    query.execute.assert_not_called()


def test_get_returns_user_records(setup_manager):
    manager, client, query = setup_manager
    expected = [
        {
            "id": "qna-1",
            "article_title": "Python",
            "question": "What is Python?",
            "answer": "A language.",
        }
    ]
    query.execute.return_value = SimpleNamespace(data=expected)

    result = manager.get()

    assert result == expected
    query.eq.assert_called_once_with("user_id", "user-123")


def test_get_filters_by_article(setup_manager):
    manager, _, query = setup_manager
    query.execute.return_value = SimpleNamespace(data=[])

    manager.get("Python")

    query.ilike.assert_called_once_with("article_title", "Python")


def test_get_returns_empty_list_when_no_records(setup_manager):
    manager, _, query = setup_manager
    query.execute.return_value = SimpleNamespace(data=None)

    assert manager.get() == []


def test_delete_qna_successfully(setup_manager):
    manager, _, query = setup_manager
    query.execute.return_value = SimpleNamespace(data=[{"id": "qna-1"}])

    assert manager.delete("qna-1") is True

    query.eq.assert_any_call("id", "qna-1")
    query.eq.assert_any_call("user_id", "user-123")


def test_delete_returns_false_when_record_not_found(setup_manager):
    manager, _, query = setup_manager
    query.execute.return_value = SimpleNamespace(data=[])

    assert manager.delete("missing-id") is False
