"""CLI for the policy document templates (Stage 2 step 6, Stage 6 step 1).

    python -m pipelines.policy_docs check            # render with fixtures, report problems
    python -m pipelines.policy_docs render --out data/interim/policies

The parsing/rendering code lives in `services/retrieval/documents.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from services.retrieval.documents import (  # noqa: F401 - re-exported for callers and tests
    PLACEHOLDER,
    POLICY_DIR,
    RENDERERS,
    PolicyFacts,
    PolicyTemplate,
    UnknownPlaceholder,
    collect_facts,
    load_templates,
    parse_template,
    problems,
    render,
)
from shared.config import REPO_ROOT, get_settings
from shared.webee.provider import build_catalog_provider

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def check(folder: Annotated[Path, typer.Option()] = POLICY_DIR) -> None:
    """Static checks plus a test render with the configured CatalogProvider."""
    templates = load_templates(folder)
    issues = [p for t in templates for p in problems(t)]
    facts = collect_facts(build_catalog_provider(get_settings()))
    for t in templates:
        try:
            render(t, facts)
        except UnknownPlaceholder as exc:
            issues.append(str(exc))
    for issue in issues:
        typer.echo(issue, err=True)
    typer.echo(f"{len(templates)} templates, {len(issues)} problems, policy {facts.policy.version}")
    if issues:
        raise typer.Exit(1)


@app.command("render")
def render_all(
    out: Annotated[Path, typer.Option()] = REPO_ROOT / "data" / "interim" / "policies",
    folder: Annotated[Path, typer.Option()] = POLICY_DIR,
) -> None:
    """Render every template with live values into `<out>/<policy_version>/`."""
    facts = collect_facts(build_catalog_provider(get_settings()))
    target = out / facts.policy.version
    target.mkdir(parents=True, exist_ok=True)
    for t in load_templates(folder):
        (target / t.path.name).write_text(render(t, facts), encoding="utf-8", newline="\n")
    typer.echo(f"rendered into {target}")


if __name__ == "__main__":
    app()
