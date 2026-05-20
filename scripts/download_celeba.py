"""Download the CelebA dataset from Kaggle."""
from pathlib import Path
import sys
import typer
from kaggle.api.kaggle_api_extended import KaggleApi

app = typer.Typer(add_completion=False)


def ensure_api() -> KaggleApi:
    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as exc:  # pragma: no cover
        typer.secho("Kaggle authentication failed. Ensure kaggle.json is configured.", fg=typer.colors.RED)
        raise typer.Exit(code=1) from exc
    return api


@app.command()
def main(
    dataset: str = typer.Option("jessicali9530/celeba-dataset", help="Kaggle dataset identifier."),
    output_dir: Path = typer.Option(Path("data/raw/celeba"), help="Destination directory."),
    force: bool = typer.Option(False, help="Force redownload even if files exist."),
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    api = ensure_api()
    typer.secho(f"Downloading {dataset} into {output_dir}", fg=typer.colors.GREEN)
    api.dataset_download_files(dataset, path=output_dir, unzip=True, force=force, quiet=False)

    for zip_file in output_dir.glob("*.zip"):
        typer.echo(f"Removing archive {zip_file.name}")
        zip_file.unlink()

    if not (output_dir / "img_align_celeba").exists():
        typer.secho("Expected img_align_celeba directory not found after extraction.", fg=typer.colors.RED)
        raise typer.Exit(code=1)

    typer.secho("CelebA download complete.", fg=typer.colors.GREEN)


if __name__ == "__main__":
    app()
