"""
foldchain CLI — entry point: `foldchain`

Commands:
  run       Run a pipeline defined in a YAML/JSON file.
  validate  Validate a pipeline file without executing it.
  stages    List all registered stage tools.
  results   Inspect the manifest from a previous run.
  cache     Cache management sub-commands (clear, list).
  hw        Show detected hardware (CPU/GPU).
"""

from __future__ import annotations

import json
import logging
import sys
import uuid
from pathlib import Path
from typing import Optional

import typer
from rich import print as rprint
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

# Import stages to trigger registration
import foldchain.stages  # noqa: F401

from .core.dag import DAGExecutor, load_pipeline
from .core.hw_detect import probe as probe_hw
from .core.registry import list_stages
from .core.storage import StorageBackend
from .schemas import StorageConfig

app = typer.Typer(
    name="foldchain",
    help="Composable orchestration for structural-biology drug-discovery pipelines.",
    rich_markup_mode="rich",
    no_args_is_help=True,
)
cache_app = typer.Typer(help="Cache management commands.")
app.add_typer(cache_app, name="cache")

console = Console()


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True, markup=True)],
    )
    logging.getLogger("fsspec").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------

@app.command()
def run(
    pipeline: Path = typer.Argument(..., help="Path to pipeline YAML or JSON file."),
    run_id: Optional[str] = typer.Option(
        None, "--run-id", "-r",
        help="Explicit run ID (default: auto-generated 8-char hex).",
    ),
    work_dir: Optional[Path] = typer.Option(
        None, "--work-dir", "-w",
        help="Working directory for stage scratch files (overrides pipeline.work_dir).",
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", "-n",
        help="Validate and plan without executing any stages.",
    ),
    resume: bool = typer.Option(
        False, "--resume",
        help="Resume a previous run: skip already-succeeded stages.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """[bold green]Run[/bold green] a foldchain pipeline from a YAML/JSON definition."""
    _configure_logging(verbose)

    rprint(f"[bold cyan]foldchain[/bold cyan] loading pipeline: [italic]{pipeline}[/italic]")

    try:
        cfg = load_pipeline(pipeline)
    except (FileNotFoundError, ValueError) as exc:
        rprint(f"[bold red]Error:[/bold red] {exc}")
        raise typer.Exit(1)

    # Hardware probe — always done before dispatching stages
    hw = probe_hw()
    _print_hw_summary(hw)

    effective_run_id = run_id or str(uuid.uuid4())[:8]
    rprint(
        f"[bold]Pipeline:[/bold] {cfg.name}  "
        f"[bold]Run ID:[/bold] {effective_run_id}  "
        f"[bold]Stages:[/bold] {len(cfg.stages)}"
    )

    try:
        executor = DAGExecutor(
            cfg,
            work_dir=work_dir,
            dry_run=dry_run,
            resume=resume,
        )
        manifest = executor.run(effective_run_id)
    except Exception as exc:
        rprint(f"[bold red]Pipeline failed:[/bold red] {exc}")
        if verbose:
            console.print_exception()
        raise typer.Exit(1)

    # Summary table
    _print_run_summary(manifest)

    if manifest.status != "success":
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------

@app.command()
def validate(
    pipeline: Path = typer.Argument(..., help="Path to pipeline YAML or JSON file."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """[bold yellow]Validate[/bold yellow] a pipeline file without executing it."""
    _configure_logging(verbose)

    try:
        cfg = load_pipeline(pipeline)
    except (FileNotFoundError, ValueError) as exc:
        rprint(f"[bold red]Validation failed:[/bold red] {exc}")
        raise typer.Exit(1)

    executor = DAGExecutor(cfg, dry_run=True)
    warnings = executor.validate()

    rprint(f"[bold]Pipeline:[/bold] {cfg.name} — [bold]{len(cfg.stages)}[/bold] stage(s)")

    if not warnings:
        rprint("[bold green]✓ Pipeline is valid.[/bold green]")
    else:
        for w in warnings:
            rprint(f"[yellow]⚠  {w}[/yellow]")
        rprint(f"\n[yellow]Pipeline valid with {len(warnings)} warning(s).[/yellow]")


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------

@app.command()
def stages(
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """[bold]List[/bold] all registered stage tools."""
    _configure_logging(verbose)

    registry = list_stages()
    if not registry:
        rprint("[yellow]No stages registered.[/yellow]")
        return

    table = Table(title="Registered foldchain Stages", show_lines=True)
    table.add_column("Tool Name", style="bold cyan", no_wrap=True)
    table.add_column("Class")
    table.add_column("Version")
    table.add_column("Description")

    for name, cls in sorted(registry.items()):
        table.add_row(
            name,
            cls.__name__,
            cls.version,
            cls.description or "—",
        )

    console.print(table)


# ---------------------------------------------------------------------------
# results
# ---------------------------------------------------------------------------

@app.command()
def results(
    run_id: str = typer.Argument(..., help="Run ID to inspect."),
    storage_root: str = typer.Option(
        "./foldchain_results", "--storage-root", "-s",
        help="Storage root where the manifest is stored.",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """[bold]Inspect[/bold] the manifest from a previous pipeline run."""
    _configure_logging(verbose)

    storage = StorageBackend(StorageConfig(root=storage_root))
    manifest_data = storage.load_manifest(run_id)

    if manifest_data is None:
        rprint(f"[bold red]No manifest found for run ID '{run_id}' in {storage_root}[/bold red]")
        raise typer.Exit(1)

    rprint(f"\n[bold]Run ID:[/bold] {run_id}")
    rprint(f"[bold]Pipeline:[/bold] {manifest_data.get('pipeline_name')}")
    rprint(f"[bold]Status:[/bold] {manifest_data.get('status')}")
    rprint(f"[bold]Created:[/bold] {manifest_data.get('created_at')}")
    rprint(f"[bold]Finished:[/bold] {manifest_data.get('finished_at', '—')}")

    table = Table(title="Stage Results", show_lines=True)
    table.add_column("Stage", style="bold")
    table.add_column("Tool")
    table.add_column("Status")
    table.add_column("Cache Hit")
    table.add_column("Duration (s)")
    table.add_column("Key Outputs")

    for stage in manifest_data.get("stages", []):
        status = stage.get("status", "?")
        color = {"success": "green", "cached": "blue", "failed": "red"}.get(status, "white")
        outputs = stage.get("outputs", {})
        key_out = ", ".join(f"{k}={_short(v)}" for k, v in list(outputs.items())[:3])
        table.add_row(
            stage.get("stage_name", "?"),
            stage.get("tool", "?"),
            f"[{color}]{status}[/{color}]",
            "✓" if stage.get("cache_hit") else "✗",
            f"{stage.get('duration_seconds', 0):.1f}" if stage.get("duration_seconds") is not None else "—",
            key_out or "—",
        )

    console.print(table)

    if verbose:
        rprint("\n[bold]Full manifest JSON:[/bold]")
        rprint(json.dumps(manifest_data, indent=2, default=str))


# ---------------------------------------------------------------------------
# hw
# ---------------------------------------------------------------------------

@app.command()
def hw() -> None:
    """[bold]Show[/bold] detected hardware (CPU/GPU) — always checked before stage dispatch."""
    _configure_logging(False)
    info = probe_hw()
    _print_hw_summary(info, verbose=True)


# ---------------------------------------------------------------------------
# cache sub-commands
# ---------------------------------------------------------------------------

@cache_app.command("clear")
def cache_clear(
    storage_root: str = typer.Option("./foldchain_results", "--storage-root", "-s"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt."),
) -> None:
    """Clear all cached stage results."""
    if not yes:
        typer.confirm("Clear ALL cached results? This cannot be undone.", abort=True)
    from .core.cache import CacheBackend
    storage = StorageBackend(StorageConfig(root=storage_root))
    n = CacheBackend(storage).clear_all()
    rprint(f"[green]Cleared {n} cache entries.[/green]")


@cache_app.command("list")
def cache_list(
    storage_root: str = typer.Option("./foldchain_results", "--storage-root", "-s"),
) -> None:
    """List all cached result keys."""
    storage = StorageBackend(StorageConfig(root=storage_root))
    entries = storage.ls(".cache")
    if not entries:
        rprint("[yellow]No cache entries found.[/yellow]")
        return
    for e in entries:
        rprint(f"  {e}")
    rprint(f"\n[bold]{len(entries)} cache entries.[/bold]")


# ---------------------------------------------------------------------------
# Rich output helpers
# ---------------------------------------------------------------------------

def _print_hw_summary(hw, verbose: bool = False) -> None:
    gpu_str = (
        f"[green]{hw.gpu_count} GPU(s): {', '.join(hw.gpu_names[:2])}[/green]"
        if hw.gpu_available
        else "[yellow]No GPU detected — CPU mode[/yellow]"
    )
    rprint(
        f"[bold]Hardware:[/bold] {hw.cpu_count} CPU core(s), "
        f"{hw.total_ram_gb:.1f} GB RAM, {gpu_str}"
    )


def _print_run_summary(manifest) -> None:
    from .schemas import RunManifest
    if isinstance(manifest, dict):
        manifest = RunManifest.model_validate(manifest)

    color = "green" if manifest.status == "success" else "red"
    elapsed = (
        (manifest.finished_at - manifest.created_at).total_seconds()
        if manifest.finished_at
        else None
    )

    rprint(
        f"\n[bold {color}]Pipeline {manifest.status.upper()}[/bold {color}] "
        f"in {elapsed:.1f}s" if elapsed else f"\n[bold {color}]Pipeline {manifest.status.upper()}[/bold {color}]"
    )

    table = Table(title=f"Run {manifest.run_id}", show_lines=True)
    table.add_column("Stage", style="bold")
    table.add_column("Status")
    table.add_column("Cache")
    table.add_column("Duration")

    for r in manifest.stages:
        status_color = {"success": "green", "cached": "blue", "failed": "red", "skipped": "dim"}.get(
            r.status, "white"
        )
        table.add_row(
            r.stage_name,
            f"[{status_color}]{r.status}[/{status_color}]",
            "✓" if r.cache_hit else "—",
            f"{r.duration_seconds:.1f}s" if r.duration_seconds is not None else "—",
        )

    console.print(table)

    for r in manifest.failed_stages():
        rprint(f"[red]  ✗ {r.stage_name}: {r.error}[/red]")


def _short(v: object, n: int = 40) -> str:
    s = str(v)
    return s if len(s) <= n else s[:n - 1] + "…"


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app()
