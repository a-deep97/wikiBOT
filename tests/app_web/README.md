# Remaining wikiBOT unit tests

These tests target the app-web modules in the public `master` branch at the time
this bundle was prepared:

- `src/app_web/components/chat_interface.py`
- `src/app_web/components/history_panel.py`
- `src/app_web/components/qna_panel.py`
- `src/app_web/components/sidebar.py`
- `src/app_web/components/search_panel.py`
- `src/app_web/search_history.py`
- `src/app_web/helpers.py`

They are additional to the backend test files from the first batch. They do not
replace those files.

## Important known product gap

The current `qna_panel.py` in `master` explicitly prompts anonymous users to
log in and returns before loading Q&A. This conflicts with the agreed product
requirement that anonymous users should use local SQLite Q&A. The test
`test_current_qna_panel_prompts_anonymous_user_to_login` documents the current
behavior; it is not an endorsement of that behavior. Once the product code is
updated, revise this test to assert that anonymous Q&A is loaded.

## Main Streamlit entry point

`src/app_web/wikibot.py` executes page setup and rendering during import.
Importing it in a normal unit test can initialize the app and backend. Test its
session and navigation flows with `streamlit.testing.v1.AppTest` in a later
integration/UI test phase, with backend construction patched or isolated.

## Run

From the project root:

```bash
python -m pytest tests/unit/app_web -v
```

Run the full unit suite:

```bash
python -m pytest tests/unit -v
```

These tests use mocks for Streamlit widgets and external services. They do not
verify Supabase RLS, actual database connectivity, or the browser rendering.
