from __future__ import annotations

import tempfile
from pathlib import Path

from ._settings import settings


LM_10X_ID = "1puReWu4AMuV0jfWTrrf8IbzNNEU6kfpo"


def _resolve_required_path(
    value: str | Path | None,
    env_var: str,
) -> Path:
    if value is None:
        value = settings().get(env_var)
    if value is None:
        raise ValueError(f"Set `{env_var}` or pass `{env_var.lower()}` explicitly.")
    return Path(value).expanduser()


def _resolve_optional_path(
    value: str | Path | None,
    env_var: str,
) -> Path | None:
    if value is None:
        value = settings().get(env_var)
    if value is None:
        return None
    return Path(value).expanduser()


def _has_csv_content(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as fh:
        prefix = fh.read(512).strip().lower()
    return bool(prefix) and b"<html" not in prefix and b"<!doctype html" not in prefix


def _write_lm_10x_summary_parquet(csv_path: Path, parquet_path: Path) -> None:
    import polars as pl

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    header = pl.read_csv(csv_path, n_rows=0).columns
    (
        pl.scan_csv(csv_path)
        .rename({col: col.lower() for col in header})
        .with_columns(
            pl.col("cik").cast(pl.Int32, strict=False),
            pl.col("filing_date")
            .cast(pl.String)
            .str.zfill(8)
            .str.strptime(pl.Date, "%Y%m%d", strict=False),
            pl.when(pl.col("cpr").cast(pl.String) == "-99")
            .then(None)
            .otherwise(pl.col("cpr").cast(pl.String))
            .str.zfill(8)
            .str.strptime(pl.Date, "%Y%m%d", strict=False)
            .alias("cpr"),
        )
        .sink_parquet(parquet_path)
    )


def drive_download(file_id: str, destination: str | Path) -> None:
    """Download a Google Drive file by its ID, creating parent directories."""
    import gdown

    destination = Path(destination).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    gdown.download(id=file_id, output=str(destination))


def ensure_lm_10x_summary_parquet(
    *,
    data_dir: str | Path | None = None,
    raw_data_dir: str | Path | None = None,
    overwrite: bool = False,
) -> Path:
    """Return the local path to the Loughran-McDonald 10X Summaries Parquet file.

    Explicit ``data_dir`` and ``raw_data_dir`` arguments take priority over
    ``DATA_DIR`` and ``RAW_DATA_DIR`` in the nearest ``.env``, followed by the
    shell. Only ``DATA_DIR`` is required.

    The default is to reuse an existing Parquet file. Otherwise the helper
    looks for ``glms/lm_10x_summary.csv`` under the raw directory, or under
    the data directory when no raw directory is set. If no CSV is available,
    it downloads the 1993–2023 file from Google Drive. Downloaded CSVs are
    temporary unless a raw directory is set. Projects can share one download
    by setting ``RAW_DATA_DIR`` to the same directory. If Google Drive limits
    downloads, save the CSV at the path shown in the error and rerun this
    function. Use ``overwrite=True`` only to request a fresh download.
    """
    data_path = _resolve_required_path(data_dir, "DATA_DIR")
    parquet_path = data_path / "glms" / "lm_10x_summary.parquet"
    if parquet_path.exists() and not overwrite:
        return parquet_path

    raw_path = _resolve_optional_path(raw_data_dir, "RAW_DATA_DIR")
    csv_path = (raw_path or data_path) / "glms" / "lm_10x_summary.csv"
    if not overwrite and _has_csv_content(csv_path):
        _write_lm_10x_summary_parquet(csv_path, parquet_path)
        return parquet_path

    from gdown.exceptions import FileURLRetrievalError
    from requests import RequestException

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=csv_path.parent) as tmp_dir:
        download = Path(tmp_dir) / csv_path.name
        try:
            drive_download(LM_10X_ID, download)
            if not _has_csv_content(download):
                raise FileURLRetrievalError("Google Drive did not return a CSV file.")
        except (FileURLRetrievalError, RequestException) as exc:
            raise RuntimeError(
                "Could not download the 1993–2023 Loughran-McDonald 10X Summaries. "
                "If Google Drive has reached its download limit, try again later. "
                "You can also use a copy you already have or try the browser link "
                f"https://drive.google.com/file/d/{LM_10X_ID}/view\n"
                f"Save the CSV as {csv_path.absolute()}\n"
                "Rerun ensure_lm_10x_summary_parquet() without overwrite=True."
            ) from exc
        _write_lm_10x_summary_parquet(download, parquet_path)
        if raw_path is not None:
            download.replace(csv_path)

    return parquet_path


__all__ = ["drive_download", "ensure_lm_10x_summary_parquet"]
