"""
llm-eval CLI
 
Usage:
  llm-eval run --provider anthropic --model claude-haiku-4-5-20251001 \
               --evaluators toxicity,hallucination --dataset samples.jsonl
  llm-eval serve
  llm-eval runs
  llm-eval report <run_id> --format markdown
"""
import asyncio
import json
import sys
from pathlib import Path
 
import click
from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
 
console = Console()
 
 
def _run_async(coro):
    return asyncio.run(coro)
 
 
@click.group()
def cli():
    """LLM Evaluation & Red-Teaming Framework"""
 
 
@cli.command()
@click.option("--provider", "-p", required=True,
              type=click.Choice(["anthropic", "openai", "ollama", "openai_compat"]),
              help="LLM provider")
@click.option("--model", "-m", required=True, help="Model name/ID")
@click.option("--evaluators", "-e", default="toxicity",
              help="Comma-separated evaluators: faithfulness,hallucination,toxicity,prompt_injection")
@click.option("--dataset", "-d", type=click.Path(exists=True),
              help="Path to .jsonl or .csv dataset file")
@click.option("--prompt", help="Single prompt to evaluate (instead of dataset)")
@click.option("--response", help="Pre-generated response to evaluate (skip generation)")
@click.option("--system-prompt", default="", help="System prompt for generation")
@click.option("--name", default="cli_run", help="Name for this eval run")
@click.option("--output", "-o", type=click.Path(), help="Save report to this directory")
@click.option("--format", "fmt", default="both",
              type=click.Choice(["json", "markdown", "both"]), help="Report format")
def run(provider, model, evaluators, dataset, prompt, response, system_prompt, name, output, fmt):
    """Run an evaluation."""
    from .evaluators.base import EvalInput
    from .runner import RunConfig, run_evaluation
    from .storage import init_db, get_run, get_run_results
    from .report import save_report
 
    ev_list = [e.strip() for e in evaluators.split(",")]
 
    async def _main():
        await init_db()
 
        # Build samples
        if dataset:
            from .datasets import load_dataset
            samples = load_dataset(dataset)
            console.print(f"[cyan]Loaded {len(samples)} samples from {dataset}[/cyan]")
        elif prompt:
            samples = [EvalInput(prompt=prompt, response=response or "")]
        else:
            console.print("[red]Provide --dataset or --prompt[/red]")
            sys.exit(1)
 
        cfg = RunConfig(
            provider=provider,
            model=model,
            name=name,
            evaluators=ev_list,
            system_prompt=system_prompt,
            generate_responses=not bool(response),
        )
 
        console.print(f"\n[bold]Starting eval run[/bold]")
        console.print(f"  Provider : [cyan]{provider}[/cyan] / [cyan]{model}[/cyan]")
        console.print(f"  Evaluators: [cyan]{', '.join(ev_list)}[/cyan]")
        console.print(f"  Samples  : {len(samples)}\n")
 
        completed = [0]
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("{task.completed}/{task.total}"),
            console=console,
        ) as progress:
            task_id = progress.add_task("Evaluating...", total=len(samples))
 
            async def cb(done, total):
                progress.update(task_id, completed=done)
 
            result = await run_evaluation(samples, cfg, progress_callback=cb)
 
        # Print summary table
        run_id = result["run_id"]
        console.print(f"\n[bold green]Run complete![/bold green] ID: [yellow]{run_id}[/yellow]\n")
 
        table = Table(title="Evaluation Summary")
        table.add_column("Evaluator", style="cyan")
        table.add_column("Avg Score", justify="right")
        table.add_column("Pass Rate", justify="right")
        table.add_column("Passed", justify="right")
        table.add_column("Total", justify="right")
 
        for ev_name, stats in result["summary"].items():
            score_color = "green" if stats["avg_score"] >= 0.8 else "yellow" if stats["avg_score"] >= 0.5 else "red"
            table.add_row(
                ev_name,
                f"[{score_color}]{stats['avg_score']:.3f}[/{score_color}]",
                f"{stats['pass_rate']:.1%}",
                str(stats["passed"]),
                str(stats["total"]),
            )
        console.print(table)
 
        # Save report
        if output:
            run_data = await get_run(run_id)
            results_data = await get_run_results(run_id)
            saved = save_report(run_data, results_data, output_dir=output, fmt=fmt)
            for p in saved:
                console.print(f"[dim]Report saved: {p}[/dim]")
 
    _run_async(_main())
 
 
@cli.command()
@click.option("--host", default="0.0.0.0", help="Bind host")
@click.option("--port", default=8000, help="Bind port")
def serve(host, port):
    """Start the FastAPI server."""
    import uvicorn
    console.print(f"[bold green]Starting LLM Eval API on http://{host}:{port}[/bold green]")
    console.print(f"[dim]Docs at http://{host}:{port}/docs[/dim]")
    uvicorn.run("llm_eval.api.main:app", host=host, port=port, reload=True)
 
 
@cli.command("runs")
def list_runs_cmd():
    """List recent eval runs."""
    from .storage import init_db, list_runs
 
    async def _main():
        await init_db()
        runs = await list_runs()
        if not runs:
            console.print("[dim]No runs found.[/dim]")
            return
 
        table = Table(title="Recent Eval Runs")
        table.add_column("ID", style="dim", width=10)
        table.add_column("Name")
        table.add_column("Provider")
        table.add_column("Model")
        table.add_column("Status")
        table.add_column("Created")
 
        for r in runs:
            status_color = "green" if r["status"] == "completed" else "yellow"
            table.add_row(
                r["id"][:8],
                r.get("name", ""),
                r.get("provider", ""),
                r.get("model", ""),
                f"[{status_color}]{r['status']}[/{status_color}]",
                r["created_at"][:19],
            )
        console.print(table)
 
    _run_async(_main())
 
 
@cli.command()
@click.argument("run_id")
@click.option("--format", "fmt", default="markdown",
              type=click.Choice(["json", "markdown"]))
@click.option("--output", "-o", type=click.Path(), default=".")
def report(run_id, fmt, output):
    """Generate a report for a completed run."""
    from .storage import init_db, get_run, get_run_results
    from .report import save_report
 
    async def _main():
        await init_db()
        run = await get_run(run_id)
        if not run:
            # Try prefix match
            from .storage import list_runs
            all_runs = await list_runs()
            matches = [r for r in all_runs if r["id"].startswith(run_id)]
            if not matches:
                console.print(f"[red]Run not found: {run_id}[/red]")
                sys.exit(1)
            run = await get_run(matches[0]["id"])
 
        results = await get_run_results(run["id"])
        saved = save_report(run, results, output_dir=output, fmt=fmt)
        for p in saved:
            console.print(f"[green]Saved:[/green] {p}")
 
    _run_async(_main())
 
 
@cli.command()
@click.argument("run_id")
def inspect(run_id):
    """Print detailed results for a run."""
    from .storage import init_db, get_run, get_run_results
 
    async def _main():
        await init_db()
        run = await get_run(run_id)
        if not run:
            console.print(f"[red]Run not found: {run_id}[/red]")
            sys.exit(1)
        results = await get_run_results(run_id)
        console.print_json(json.dumps({"run": run, "results": results}, indent=2, default=str))
 
    _run_async(_main())
 
 
if __name__ == "__main__":
    cli()
 
 