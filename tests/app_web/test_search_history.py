import json

from src.app_web import search_history


def test_load_history_returns_empty_when_file_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(search_history, "HISTORY_FILE", tmp_path / "missing.json")
    assert search_history.load_search_history() == []


def test_load_history_filters_non_strings_and_limits_items(tmp_path, monkeypatch):
    path = tmp_path / "history.json"
    path.write_text(json.dumps(["A", 2, "B", None, "C"]), encoding="utf-8")
    monkeypatch.setattr(search_history, "HISTORY_FILE", path)

    assert search_history.load_search_history() == ["A", "B", "C"]


def test_load_history_handles_invalid_json(tmp_path, monkeypatch):
    path = tmp_path / "history.json"
    path.write_text("{invalid", encoding="utf-8")
    monkeypatch.setattr(search_history, "HISTORY_FILE", path)

    assert search_history.load_search_history() == []


def test_save_history_creates_parent_and_caps_items(tmp_path, monkeypatch):
    path = tmp_path / "nested" / "history.json"
    monkeypatch.setattr(search_history, "HISTORY_FILE", path)
    values = [f"Article {i}" for i in range(search_history.MAX_RECENT_SEARCHES + 3)]

    search_history.save_search_history(values)

    assert json.loads(path.read_text(encoding="utf-8")) == values[:10]


def test_add_search_puts_new_item_first_and_deduplicates_case_insensitively(
    tmp_path, monkeypatch
):
    path = tmp_path / "history.json"
    monkeypatch.setattr(search_history, "HISTORY_FILE", path)
    path.write_text(json.dumps(["Python", "Java"]), encoding="utf-8")

    result = search_history.add_search("  python  ")

    assert result == ["python", "Java"]
    assert json.loads(path.read_text(encoding="utf-8")) == result


def test_add_search_ignores_blank_title(tmp_path, monkeypatch):
    path = tmp_path / "history.json"
    monkeypatch.setattr(search_history, "HISTORY_FILE", path)
    path.write_text(json.dumps(["Python"]), encoding="utf-8")

    assert search_history.add_search("   ") == ["Python"]
