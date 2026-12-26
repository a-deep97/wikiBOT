
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from src.services import auth_service


@patch("src.services.auth_service.create_supabase_client")
def test_sign_in_successfully(mock_create_client):
    client = MagicMock()
    user = SimpleNamespace(id="user-123")
    session = SimpleNamespace(access_token="token")

    client.auth.sign_in_with_password.return_value = SimpleNamespace(
        user=user,
        session=session,
    )
    mock_create_client.return_value = client

    returned_client, returned_user = auth_service.sign_in(
        "  user@example.com  ",
        "password123",
    )

    assert returned_client is client
    assert returned_user is user
    client.auth.sign_in_with_password.assert_called_once_with({
        "email": "user@example.com",
        "password": "password123",
    })


@patch("src.services.auth_service.create_supabase_client")
def test_sign_in_fails_when_user_is_missing(mock_create_client):
    client = MagicMock()
    client.auth.sign_in_with_password.return_value = SimpleNamespace(
        user=None,
        session=SimpleNamespace(access_token="token"),
    )
    mock_create_client.return_value = client

    with pytest.raises(ValueError, match="Authentication failed"):
        auth_service.sign_in("user@example.com", "password123")


@patch("src.services.auth_service.create_supabase_client")
def test_sign_in_fails_when_session_is_missing(mock_create_client):
    client = MagicMock()
    client.auth.sign_in_with_password.return_value = SimpleNamespace(
        user=SimpleNamespace(id="user-123"),
        session=None,
    )
    mock_create_client.return_value = client

    with pytest.raises(ValueError, match="Authentication failed"):
        auth_service.sign_in("user@example.com", "password123")


@patch("src.services.auth_service.create_supabase_client")
def test_sign_in_propagates_supabase_errors(mock_create_client):
    client = MagicMock()
    client.auth.sign_in_with_password.side_effect = RuntimeError("Network error")
    mock_create_client.return_value = client

    with pytest.raises(RuntimeError, match="Network error"):
        auth_service.sign_in("user@example.com", "password123")


def test_sign_out_calls_supabase_sign_out():
    client = MagicMock()

    auth_service.sign_out(client)

    client.auth.sign_out.assert_called_once_with()
