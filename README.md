# era_py

Helpers for the Python port of *Empirical Research in Accounting: Tools and Methods*.

The `era_pl` Polars API is used by `era_pl_book` and its companion materials.
Install it with `pip install "era-py[polars]"` and import `era_pl`.

[Website](https://iangow.github.io/era_py/) |
[Changelog](https://iangow.github.io/era_py/news/index.html)

## Install

```
pip install era-py
pip install "era-py[ibis]"
pip install "era-py[polars]"
pip install "era-py[polars,wrds]"
pip install "era-py[tables]"
```

For repository development, prefer the checked-in virtual environment:

```bash
.venv/bin/python -m pytest
```

`era-py` provides two import paths:

- `import era_py` is the base API built around pandas workflows. Install the
  `ibis` extra for the Ibis/Postgres event-study and WRDS helpers.
- `import era_pl` is the Polars API and requires `pip install "era-py[polars]"`.

## Usage
```python
from era_py import data_info, load_data, ols_dropcollinear

camp = load_data("camp_attendance")
camp_info = data_info("camp_attendance")
```

Use `data_info(name)` to inspect a dataset's description, provenance, shape,
schema, and variable definitions without loading its observations. Use
`data_catalog()` to return the same information for every packaged dataset.

## WRDS data for the book

The [chapter templates](https://github.com/iangow/era_pl_templates) install
`era-data` with the `wrds` extra. From the template project directory, run

```bash
uv run era-data fetch
```

This downloads any missing WRDS tables for the book. Existing files are
left alone. Use `uv run era-data update` to download missing tables and
refresh older copies, or `uv run era-data check` to check local files offline.
Add `--chapter pead` to any command to select one chapter. You can repeat
`--chapter` to select several.

The commands read `data_manifest.toml` from the current directory and use
[`db2pq`](https://iangow.github.io/db2pq/cli.html) with the project's
`DATA_DIR` and WRDS credentials. Add `--dry-run` to `fetch` or `update`
to preview downloads offline. Set `DB2PQ_ARCHIVE=1` to archive older
copies on update.

## Choosing a Parquet data directory

Suppose your shell exports `DATA_DIR=~/pq_data` and you want a particular
project to use a fixed snapshot. Put `DATA_DIR=~/snapshots/2023` in that
project's `.env` file.

```python
from era_pl import load_parquet

company = load_parquet("company", "comp")                         # snapshot
other = load_parquet("company", "comp", data_dir="~/pq_data")    # explicit
```

Both `era_pl.load_parquet()` and `era_py.load_parquet()` use the first
available setting in this order.

1. The `data_dir` argument.
2. `DATA_DIR` in the nearest `.env`, starting in the working directory and
   searching up through its parents.
3. `DATA_DIR` in the process environment, usually inherited from the shell.

Only the nearest file is read. A missing key falls back to the environment.
The lookup runs on each call and leaves `os.environ` unchanged. Set
`PYTHON_DOTENV_DISABLED=1` in the environment to ignore `.env` files.
The SEC and 10X helpers follow the same order for `USER_AGENT` and
`RAW_DATA_DIR`, using `user_agent` and `raw_data_dir` as explicit arguments.

### Reusing the 10X Summaries

`era_pl.ensure_lm_10x_summary_parquet()` reuses the Parquet file in
`DATA_DIR/glms`. If you keep separate Parquet directories for the book and
the exercises, set `RAW_DATA_DIR` to the same directory in both projects
before the first download. Each project can then build its own Parquet
file from one CSV.

If Google Drive limits downloads, you can use an existing copy of the
[1993–2023 CSV](https://drive.google.com/file/d/1puReWu4AMuV0jfWTrrf8IbzNNEU6kfpo/view).
Save it as `glms/lm_10x_summary.csv` under `RAW_DATA_DIR` or, if that is
unset, under `DATA_DIR`. Rerun the function without `overwrite=True`.
The browser link can also be subject to the limit, so you may need to
try again later.

## Testing Optional Dependencies

For quick checks of optional extras without changing your local environment, use
`uv run --with ...`:

```bash
PYTHONPATH=src uv run --with polars python -c "import era_pl; print(era_pl.__version__)"
```

This is useful for verifying the `era_pl` import path and other Polars-specific
behavior without permanently installing `polars` into your project environment.

## Website

The changelog is maintained in `CHANGELOG.md` and included in the website, so
release notes need to be edited in only one place. The site uses Quarto and
quartodoc, following the `db2pq` documentation setup. Build and publish with:

```bash
./scripts/build-docs.sh
./scripts/publish-docs.sh
```

See [the documentation build instructions](docs/README.md) for setup details.
The build reads source docstrings and packaged dataset metadata; it does not
run external-data examples or require access to research databases.
