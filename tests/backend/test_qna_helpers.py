
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.app_web import helpers


def test_anonymous_user_uses_sqlite_manager():
    sqlite_manager = MagicMock()
    backend = SimpleNamespace(qna=sqlite_manager)

    with patch.object(helpers.st, "session_state", {}):
        manager = helpers._get_qna_manager(backend)

    assert manager is sqlite_manager


def test_authenticated_user_uses_supabase_manager():
    client = MagicMock()
    user = SimpleNamespace(id="user-123")
    backend = SimpleNamespace(qna=MagicMock())

    with (
        patch.object(
            helpers.st,
            "session_state",
            {"supabase_client": client, "supabase_user": user},
        ),
        patch.object(helpers, "SupabaseQnAManager") as manager_class,
    ):
        manager = helpers._get_qna_manager(backend)

    manager_class.assert_called_once_with(
        client=client,
        user_id="user-123",
    )
    assert manager is manager_class.return_value


def test_authenticated_user_without_client_raises_error():
    user = SimpleNamespace(id="user-123")
    backend = SimpleNamespace(qna=MagicMock())

    with patch.object(
        helpers.st,
        "session_state",
        {"supabase_user": user},
    ):
        with pytest.raises(RuntimeError, match="Supabase client is unavailable"):
            helpers._get_qna_manager(backend)


def test_add_qna_routes_to_selected_manager():
    sqlite_manager = MagicMock()
    sqlite_manager.add.return_value = True
    backend = SimpleNamespace(qna=sqlite_manager)

    with patch.object(helpers.st, "session_state", {}):
        result = helpers.add_qna(
            backend,
            "Python",
            "What is Python?",
            "A language.",
        )

    assert result is True
    sqlite_manager.add.assert_called_once_with(
        "Python",
        "What is Python?",
        "A language.",
    )


def test_get_qna_routes_to_selected_manager():
    sqlite_manager = MagicMock()
    expected = [{"id": 1, "question": "What is Python?"}]
    sqlite_manager.get.return_value = expected
    backend = SimpleNamespace(qna=sqlite_manager)

    with patch.object(helpers.st, "session_state", {}):
        result = helpers.get_qna(backend, "Python")

    assert result == expected
    sqlite_manager.get.assert_called_once_with("Python")


def test_delete_qna_routes_to_selected_manager():
    sqlite_manager = MagicMock()
    sqlite_manager.delete.return_value = True
    backend = SimpleNamespace(qna=sqlite_manager)

    with patch.object(helpers.st, "session_state", {}):
        result = helpers.delete_qna(backend, 1)

    assert result is True
    sqlite_manager.delete.assert_called_once_with(1)
