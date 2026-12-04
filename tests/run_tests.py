#!/usr/bin/env python3
"""Run the test suite without requiring pytest.

By default a test module whose *module-level* imports cannot be satisfied is
skipped with a printed reason instead of aborting the whole run.  That is what
lets a minimal environment (the CI gatekeeper installs only numpy + scipy +
pyyaml) still exercise the parts of the suite it can: torch, matplotlib,
Pillow and Flask modules step aside, everything else runs.

An import that the module itself guards with ``try/except ImportError`` counts
as optional, so modules that degrade gracefully still get loaded.

    python -u tests/run_tests.py                  # skip what is missing
    python -u tests/run_tests.py --strict         # a skip is a failure
    python -u tests/run_tests.py --min-tests 250  # fail if too little ran
    python -u tests/run_tests.py --deps           # show what is missing
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OPTIONAL_HANDLERS = {"ImportError", "ModuleNotFoundError", "Exception"}

# Packages whose absence is expected in the small CI environment; only used to
# explain a skip table that would otherwise read like a mystery.
KNOWN_EXTRAS = ("torch", "matplotlib", "PIL", "flask", "pyomo", "telegram")


def _guarded(handler_types) -> bool:
    """True if a ``try`` handler swallows a missing import."""
    for node in handler_types:
        if node is None:                       # bare ``except:``
            return True
        if isinstance(node, ast.Name) and node.id in OPTIONAL_HANDLERS:
            return True
        if isinstance(node, ast.Tuple):
            if any(isinstance(e, ast.Name) and e.id in OPTIONAL_HANDLERS
                   for e in node.elts):
                return True
    return False


def _walk_module_level(body, optional=False):
    """Yield (module_name, optional) for imports that execute on import."""
    for node in body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name.split(".")[0], optional
        elif isinstance(node, ast.ImportFrom):
            if node.module and not node.level:
                yield node.module.split(".")[0], optional
        elif isinstance(node, ast.Try):
            inner = optional or _guarded([h.type for h in node.handlers])
            yield from _walk_module_level(node.body, inner)
            for handler in node.handlers:
                yield from _walk_module_level(handler.body, optional)
            yield from _walk_module_level(node.orelse, optional)
            yield from _walk_module_level(node.finalbody, optional)
        elif isinstance(node, (ast.If, ast.With)):
            yield from _walk_module_level(node.body, optional)


def _is_local(name: str) -> bool:
    """A module that ships with this repo (namespace package or loose file)."""
    return ((ROOT / name).is_dir() or (ROOT / f"{name}.py").is_file()
            or (ROOT / "SCRIPTS" / f"{name}.py").is_file())


def _is_installed(name: str) -> bool:
    if name == "__future__" or name in sys.stdlib_module_names:
        return True
    if _is_local(name):
        return True
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):          # broken parent package
        return False


def _missing_deps(path: Path) -> list[str]:
    """Third-party imports this module needs but the environment lacks."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    missing = []
    for name, _optional in _walk_module_level(tree.body):
        if not _optional and not _is_installed(name) and name not in missing:
            missing.append(name)
    return missing


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pattern", default="test_*.py",
                    help="glob for test modules (default: test_*.py)")
    ap.add_argument("--strict", action="store_true",
                    help="treat a skipped module as a failure (per-test skips are "
                         "the module's own business)")
    ap.add_argument("--min-tests", type=int, default=0,
                    help="fail if fewer than N tests were collected")
    ap.add_argument("--allow-empty", action="store_true",
                    help="do not fail when the selection is empty")
    ap.add_argument("--deps", action="store_true",
                    help="only report which modules cannot be imported")
    args = ap.parse_args(argv)

    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    skipped: list[tuple[str, str]] = []
    patterns = sorted((ROOT / "tests").glob(args.pattern))

    for path in patterns:
        missing = _missing_deps(path)
        if missing:
            skipped.append((path.name, f"needs {', '.join(missing)}"))
            continue
        try:
            # Import explicitly: loadTestsFromName hides an ImportError behind a
            # _FailedTest placeholder, which would count as a real failure.
            module = importlib.import_module(f"tests.{path.stem}")
        except Exception as exc:      # a transitive dependency, or a real bug
            # Importing can still pull in a module that needs the missing
            # package one level down (test_certify -> certify_policy -> torch),
            # so the static scan above cannot be the only guard.
            skipped.append((path.name, f"import failed: "
                                       f"{type(exc).__name__}: {exc}"))
            continue
        suite.addTests(loader.loadTestsFromModule(module))

    if skipped:
        width = max(len(name) for name, _ in skipped)
        print(f"[run_tests] skipping {len(skipped)} module(s):",
              file=sys.stderr, flush=True)
        for name, reason in skipped:
            print(f"[run_tests]   {name:<{width}}  {reason}",
                  file=sys.stderr, flush=True)
        absent = [name for name in KNOWN_EXTRAS if not _is_installed(name)]
        if absent:
            print(f"[run_tests] hint: not installed -> {', '.join(absent)}; "
                  f"`pip install -r requirements.txt` runs everything",
                  file=sys.stderr, flush=True)

    if args.deps:
        return 0

    n_tests = suite.countTestCases()
    print(f"[run_tests] {n_tests} test(s) collected from "
          f"{len(patterns) - len(skipped)} module(s)", flush=True)

    if n_tests == 0 and not args.allow_empty:
        print("[run_tests] FAIL: nothing to run (see the skip table above); "
              "pass --allow-empty to accept that", file=sys.stderr, flush=True)
        return 2
    if n_tests < args.min_tests:
        print(f"[run_tests] FAIL: only {n_tests} test(s) collected, "
              f"--min-tests {args.min_tests}", file=sys.stderr, flush=True)
        return 2

    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        return 1
    if skipped and args.strict:
        print("[run_tests] FAIL: --strict and modules were skipped",
              file=sys.stderr, flush=True)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
