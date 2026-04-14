"""CLI entry point for Boundary Layer deep research."""

from __future__ import annotations

import io
import logging
import sys

import click

# Ensure stdout/stderr can handle Unicode on Windows (em dashes, £, etc.)
if sys.stdout.encoding and sys.stdout.encoding.lower().replace("-", "") != "utf8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

from boundary_layer_research.runner import run_batch, run_research


def _configure_library_logging(verbose: bool) -> None:
    """Keep verbose project logs without emitting raw third-party HTTP debug URLs."""
    http_library_level = logging.INFO if verbose else logging.WARNING
    logging.getLogger("urllib3").setLevel(http_library_level)
    logging.getLogger("urllib3.connectionpool").setLevel(http_library_level)


@click.group()
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging.")
def main(verbose: bool) -> None:
    """Boundary Layer deep research engine for offshore wind farms."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    _configure_library_logging(verbose)


@main.command()
@click.argument("wind_farm_id", type=str)
@click.option("--provider", "-p", default=None, type=click.Choice(["openrouter", "cloud", "local", "ollama", "vllm"], case_sensitive=False), help="LLM provider (default: env RESEARCH_LLM_PROVIDER or openrouter).")
@click.option("--config", "-c", "config_path", default=None, help="Path to TrajectoryKit YAML config.")
@click.option("--dry-run", is_flag=True, help="Build prompt without calling TrajectoryKit.")
@click.option("--no-persist", is_flag=True, help="Skip writing report to Supabase.")
@click.option("--tk-verbose", is_flag=True, help="Enable TrajectoryKit verbose output.")
def single(wind_farm_id: str, provider: str | None, config_path: str | None, dry_run: bool, no_persist: bool, tk_verbose: bool) -> None:
    """Run deep research for a single wind farm by database ID."""
    report = run_research(
        wind_farm_id,
        provider=provider,
        config_path=config_path,
        verbose=tk_verbose,
        dry_run=dry_run,
        persist=not no_persist,
    )

    click.echo(report.to_json())

    if report.confidence == "low" and not dry_run:
        sys.exit(1)


@main.command()
@click.option("--ids", default=None, help="Comma-separated wind farm IDs (e.g. 1,2,3).")
@click.option("--limit", "-n", default=10, show_default=True, help="Max wind farms to process.")
@click.option("--offset", default=0, show_default=True, help="DB offset for batch selection.")
@click.option("--provider", "-p", default=None, type=click.Choice(["openrouter", "cloud", "local", "ollama", "vllm"], case_sensitive=False), help="LLM provider (default: env RESEARCH_LLM_PROVIDER or openrouter).")
@click.option("--config", "-c", "config_path", default=None, help="Path to TrajectoryKit YAML config.")
@click.option("--dry-run", is_flag=True, help="Build prompts without calling TrajectoryKit.")
@click.option("--no-persist", is_flag=True, help="Skip writing reports to Supabase.")
@click.option("--tk-verbose", is_flag=True, help="Enable TrajectoryKit verbose output.")
@click.option("--delay", default=2.0, show_default=True, help="Seconds between research calls (rate limiting).")
def batch(
    ids: str | None,
    limit: int,
    offset: int,
    provider: str | None,
    config_path: str | None,
    dry_run: bool,
    no_persist: bool,
    tk_verbose: bool,
    delay: float,
) -> None:
    """Run deep research for multiple wind farms."""
    id_list = [s.strip() for s in ids.split(",") if s.strip()] if ids else None

    def on_progress(index: int, total: int, report):
        status = "OK" if report.confidence != "low" else "LOW"
        click.echo(f"  [{index + 1}/{total}] {report.wind_farm_id} — {status} ({report.classification})")

    reports = run_batch(
        ids=id_list,
        limit=limit,
        offset=offset,
        provider=provider,
        config_path=config_path,
        verbose=tk_verbose,
        dry_run=dry_run,
        persist=not no_persist,
        delay=delay,
        on_progress=on_progress,
    )

    # Summary
    click.echo(f"\n{'='*60}")
    click.echo(f"Processed: {len(reports)}")
    click.echo(f"  High confidence: {sum(1 for r in reports if r.confidence == 'high')}")
    click.echo(f"  Medium confidence: {sum(1 for r in reports if r.confidence == 'medium')}")
    click.echo(f"  Low confidence: {sum(1 for r in reports if r.confidence == 'low')}")

    classifications = {}
    for r in reports:
        classifications[r.classification] = classifications.get(r.classification, 0) + 1
    for cls, count in sorted(classifications.items()):
        click.echo(f"  {cls}: {count}")


@main.command()
@click.argument("wind_farm_id", type=str)
def show(wind_farm_id: str) -> None:
    """Show a cached research report from Supabase."""
    from boundary_layer_research.store import get_report

    report = get_report(wind_farm_id)
    if report is None:
        click.echo(f"No report found for wind farm {wind_farm_id}")
        sys.exit(1)

    click.echo(report.to_json())


if __name__ == "__main__":
    main()
