"""Small contract tests for UI behavior and navigation helpers.

The main Streamlit entry point (wikibot.py) executes the app at import time.
It is intentionally tested with Streamlit AppTest in the integration/E2E phase,
not imported as an ordinary unit-test module.
"""

from src.app_web import helpers


def test_navigation_chat_section_constant():
    assert helpers.CHAT_SECTION == "Chat"


def test_count_words_handles_empty_sections():
    assert helpers.count_words([]) == 0


def test_chunk_body_handles_empty_content():
    assert helpers.chunk_body("") == ""
