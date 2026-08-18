# lcrag/cli.py
from __future__ import annotations

import sys

import typer

from . import ingest as ingest_mod
from . import query as query_mod

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def ingest(path: str) -> None:
    """Ingest a directory of PDFs into the Chroma store."""
    try:
        chunks = ingest_mod.ingest(path)
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"stored {chunks} chunks in Chroma")


@app.command()
def query(question: str) -> None:
    """Ask a question; answer streams, then sources are printed."""
    try:
        for token in query_mod.query(question):
            sys.stdout.write(token)
            sys.stdout.flush()
    except Exception as exc:  # pragma: no cover - network/model errors vary
        typer.echo(f"\nerror: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    sys.stdout.write("\n\n--- sources ---\n")
    for doc in query_mod.sources(question):
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "")
        where = f"{src}" + (f" p.{page}" if page != "" else "")
        typer.echo(f"* {where}\n  {doc.page_content[:200]}...\n")


@app.command()
def status() -> None:
    """Show what's in the Chroma store."""
    info = query_mod.status()
    typer.echo(f"collection: {info['collection']} ({info['chunks']} chunks)")


if __name__ == "__main__":
    app()
