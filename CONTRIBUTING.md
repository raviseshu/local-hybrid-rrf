# Contribution Guide

## Development setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Running the tests

```powershell
python -m pytest -q
python -m compileall -q src demo.py tests
python demo.py
```

Tests use the dependency-free hashing embedder and must not access the network.
Keep the full test run under 60 seconds.

## Coding conventions

- Python 3.10 or newer.
- Prefer type hints and explicit error handling.
- Keep modules small and cohesive; avoid adding comments unless they explain
  non-obvious decisions.
- Update `SPEC.md` when behavior changes.
- Update `README.md` and `CHANGELOG.md` for user-visible changes.

## Pull request checklist

- [ ] Tests added or updated for changed behavior
- [ ] `python -m pytest -q` passes
- [ ] `python -m compileall -q src demo.py tests` passes
- [ ] `python demo.py` still runs end to end
- [ ] Documentation and specification updated
- [ ] No secrets or local databases committed