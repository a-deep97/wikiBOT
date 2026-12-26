# wikiBOT — remaining unit tests

This archive contains the remaining app-web unit tests, in a structured folder.
It is intended to be extracted into the root of the wikiBOT repository and
merged with the backend tests from the earlier test bundle.

## Contents

- `tests/unit/app_web/` — tests for helpers, search history/search panel,
  chat interface, history panel, Q&A panel and sidebar.
- `tests/unit/app_web/README.md` — scope, known behavior gap and run commands.

## Setup

Install project dependencies and pytest:

```bash
pip install -e .
pip install pytest
```

If the project is not installed as a package, run tests from the repository root
and ensure the root is on `PYTHONPATH`.

## Run

```bash
python -m pytest tests/unit/app_web -v
```

The tests are mocks-based unit tests. They are not integration or end-to-end
tests. In particular, they do not contact Supabase or validate RLS policies.

## Compatibility note

The tests were authored against the public `master` source retrieved on
2026-11-13. Review any failures against the checked-out branch before changing
application code. Do not change production behavior merely to satisfy a test
without confirming that the test matches the intended wikiBOT requirement.
