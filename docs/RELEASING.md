# Releasing

The name `todds` was free on PyPI on 2026-11-28 (pypi.org/project/todds returned 404).

1. Bump `version` in `pyproject.toml` and `__version__` in `src/todds/__init__.py`; add a
   section to `CHANGELOG.md`.
2. `pytest` and `pyflakes src`.
3. `python -m build && twine check dist/*`. The sdist and the wheel contain the package
   only: `results/`, `paper/`, `docs/`, `evaluation/` and `tests/` stay in the repository.
4. Smoke test in a fresh environment:
   `python -m venv /tmp/v && /tmp/v/bin/pip install dist/todds-*.whl` then fit a
   `TopicModel(embedding="hash:256")` on a toy corpus (no API key needed).
5. Upload: `twine upload dist/*` with a PyPI token, or publish a GitHub release and let
   `.github/workflows/publish.yml` do it by trusted publishing (declare the repository and
   the workflow on pypi.org first, and create the `pypi` environment on GitHub).

Before the first upload: add `[project.urls]` (repository, issues) to `pyproject.toml` once
the repository is public; a release on PyPI cannot be re-uploaded under the same version.
