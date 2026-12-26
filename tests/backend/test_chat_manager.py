
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.backend.chat_manager import ChatManager


@pytest.fixture
def setup_manager():
    client = MagicMock()
    query = MagicMock()

    for method in ("select", "insert", "delete", "eq", "order"):
        getattr(query, method).return_value = query

    client.table.return_value = query

    manager = ChatManager(client, "user-123")
    return manager, client, query


def test_create_chat_successfully(setup_manager):
    manager, client, query = setup_manager
    query.execute.return_value = SimpleNamespace(
        data=[{"id": "chat-1"}]
    )

    result = manager.create_chat("My chat", "Python", "qwen")

    assert result == "chat-1"
    client.table.assert_called_with("chats")
    query.insert.assert_called_once_with({
        "user_id": "user-123",
        "title": "My chat",
        "article_title": "Python",
        "model_key": "qwen",
    })


def test_create_chat_truncates_title(setup_manager):
    manager, _, query = setup_manager
    query.execute.return_value = SimpleNamespace(
        data=[{"id": "chat-1"}]
    )

    long_title = "A" * 300
    manager.create_chat(long_title, "Python", "qwen")

    inserted_data = query.insert.call_args.args[0]
    assert len(inserted_data["title"]) == 255


def test_create_chat_raises_when_insert_returns_no_data(setup_manager):
    manager, _, query = setup_manager
    query.execute.return_value = SimpleNamespace(data=[])

    with pytest.raises(RuntimeError):
        manager.create_chat("My chat", "Python", "qwen")


def test_add_user_message_successfully(setup_manager):
    manager, client, query = setup_manager
    query.execute.return_value = SimpleNamespace(data=[{"id": "chat-1"}])

    manager.add_message("chat-1", "user", "What is Python?")

    client.table.assert_any_call("chats")
    client.table.assert_any_call("messages")
    query.insert.assert_called_once_with({
        "chat_id": "chat-1",
        "role": "user",
        "content": "What is Python?",
        "sources": [],
    })


def test_add_message_with_sources(setup_manager):
    manager, _, query = setup_manager
    query.execute.return_value = SimpleNamespace(data=[{"id": "chat-1"}])
    sources = [{"title": "Python", "url": "https://example.com"}]

    manager.add_message("chat-1", "assistant", "Python is a language.", sources)

    inserted_data = query.insert.call_args.args[0]
    assert inserted_data["sources"] == sources


def test_add_message_rejects_invalid_role(setup_manager):
    manager, client, query = setup_manager

    with pytest.raises(ValueError):
        manager.add_message("chat-1", "system", "Invalid role")

    client.table.assert_not_called()
    query.insert.assert_not_called()


def test_add_message_rejects_unowned_chat(setup_manager):
    manager, _, query = setup_manager
    query.execute.return_value = SimpleNamespace(data=[])

    with pytest.raises(PermissionError):
        manager.add_message("other-chat", "user", "Hello")

    query.insert.assert_not_called()


def test_list_chats_returns_records(setup_manager):
    manager, _, query = setup_manager
    expected = [{"id": "chat-1", "title": "Python"}]
    query.execute.return_value = SimpleNamespace(data=expected)

    assert manager.list_chats() == expected
    query.eq.assert_called_once_with("user_id", "user-123")


def test_list_chats_returns_empty_list(setup_manager):
    manager, _, query = setup_manager
    query.execute.return_value = SimpleNamespace(data=None)

    assert manager.list_chats() == []


def test_get_messages_successfully(setup_manager):
    manager, _, query = setup_manager
    messages = [{"role": "user", "content": "Hello"}]
    query.execute.side_effect = [
        SimpleNamespace(data=[{"id": "chat-1"}]),
        SimpleNamespace(data=messages),
    ]

    assert manager.get_messages("chat-1") == messages


def test_get_messages_rejects_unowned_chat(setup_manager):
    manager, _, query = setup_manager
    query.execute.return_value = SimpleNamespace(data=[])

    with pytest.raises(PermissionError):
        manager.get_messages("other-chat")


def test_delete_chat_scopes_by_user(setup_manager):
    manager, _, query = setup_manager

    manager.delete_chat("chat-1")

    query.eq.assert_any_call("id", "chat-1")
    query.eq.assert_any_call("user_id", "user-123")
    query.delete.assert_called_once()
