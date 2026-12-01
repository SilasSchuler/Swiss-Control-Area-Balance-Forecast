"""Architecture rules: who may import what under src/."""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parent.parent / "src"
ROOT = SRC.parent
PURE = ("periods", "weights", "evaluation", "promotion", "models", "search")
FORBIDDEN_IN_PURE = (
    "src.ingestion.db", "src.ingestion.storage", "src.ingestion.repository", "src.ingestion.config",
    "mlflow", "subprocess",
)


def imported_modules(path: Path) -> set[str]:
    """Absolute dotted names imported by the file, relative imports resolved against its package."""
    package = list(path.relative_to(ROOT).with_suffix("").parts[:-1])
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - (node.level - 1)] if node.level else []
            module = ".".join([*base, *(node.module.split(".") if node.module else [])])
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
    return names


def matches(name: str, forbidden: str) -> bool:
    return name == forbidden or name.startswith(forbidden + ".")


def test_only_the_registry_imports_mlflow():
    """The registry is the only place that talks to the MLflow tracking server."""
    registry = SRC / "training" / "registry.py"
    offenders = [
        f"{path.relative_to(ROOT)} imports {name}"
        for path in SRC.rglob("*.py") if path != registry
        for name in sorted(imported_modules(path)) if matches(name, "mlflow")
    ]
    assert not offenders, "; ".join(offenders)


@pytest.mark.parametrize("module", PURE)
def test_pure_training_modules_import_no_io(module):
    """Domain logic stays free of I/O so it tests without services."""
    path = SRC / "training" / f"{module}.py"
    names = imported_modules(path)
    offenders = [
        f"{path.relative_to(ROOT)} imports {name} (forbidden: {bad})"
        for bad in FORBIDDEN_IN_PURE for name in sorted(names) if matches(name, bad)
    ]
    assert not offenders, "; ".join(offenders)
