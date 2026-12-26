from unittest.mock import MagicMock

from src.app_web.components import search_panel


def test_render_search_panel_returns_selected_article(monkeypatch):
    state = {}
    monkeypatch.setattr(search_panel.st, "session_state", state)
    searchbox = MagicMock(return_value="Python")
    monkeypatch.setattr(search_panel, "st_searchbox", searchbox)
    monkeypatch.setattr(search_panel.st, "subheader", MagicMock())

    result = search_panel.render_search_panel(MagicMock(), ["Python", "Java"])

    assert result == "Python"
    assert searchbox.call_args.kwargs["default_options"] == ["Python", "Java"]
    assert searchbox.call_args.kwargs["key"] == "wiki_article_search_0"


def test_render_search_panel_uses_pending_article(monkeypatch):
    state = {"pending_article": "Restored article", "searchbox_version": 3}
    monkeypatch.setattr(search_panel.st, "session_state", state)
    monkeypatch.setattr(search_panel, "st_searchbox", MagicMock(return_value="Other"))
    monkeypatch.setattr(search_panel.st, "subheader", MagicMock())

    result = search_panel.render_search_panel(MagicMock(), [])

    assert result == "Restored article"
    assert "pending_article" not in state


def test_search_callback_returns_recent_options_for_blank_query(monkeypatch):
    state = {}
    monkeypatch.setattr(search_panel.st, "session_state", state)
    searchbox = MagicMock()
    monkeypatch.setattr(search_panel, "st_searchbox", searchbox)
    monkeypatch.setattr(search_panel.st, "subheader", MagicMock())

    search_panel.render_search_panel(MagicMock(), ["Python"])
    callback = searchbox.call_args.kwargs["search_function"]

    assert callback("   ") == ["Python"]


def test_search_callback_trims_query_before_search(monkeypatch):
    state = {}
    search = MagicMock(return_value=["Python"])
    monkeypatch.setattr(search_panel.st, "session_state", state)
    searchbox = MagicMock()
    monkeypatch.setattr(search_panel, "st_searchbox", searchbox)
    monkeypatch.setattr(search_panel.st, "subheader", MagicMock())

    search_panel.render_search_panel(search, [])
    callback = searchbox.call_args.kwargs["search_function"]

    assert callback("  py  ") == ["Python"]
    search.assert_called_once_with("py")
