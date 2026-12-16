from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest
from gdown.exceptions import FileURLRetrievalError

from era_pl import drive_download, ensure_lm_10x_summary_parquet
import era_py.downloads as downloads


CSV_TEXT = """CIK,FILING_DATE,CPR,FORM_TYPE,ACC_NUM,GROSSFILESIZE
1001,20010131,20001231,10-K,0001,1234
"""


def test_drive_download_uses_installed_gdown_api(tmp_path):
    destination = tmp_path / "nested" / "summary.csv"
    # Check the installed signature so removed keywords such as fuzzy fail here.
    with patch("gdown.download", autospec=True) as download:
        drive_download("file-id", destination)

    download.assert_called_once_with(id="file-id", output=str(destination))
    assert destination.parent.is_dir()


def test_ensure_lm_10x_summary_parquet_uses_existing_raw_csv(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    raw_dir = tmp_path / "raw"
    csv_path = raw_dir / "glms" / "lm_10x_summary.csv"
    csv_path.parent.mkdir(parents=True)
    csv_path.write_text(CSV_TEXT, encoding="utf-8")

    def fail_download(*args, **kwargs):
        raise AssertionError("download should be skipped when raw CSV exists")

    monkeypatch.setattr(downloads, "drive_download", fail_download)

    parquet_path = ensure_lm_10x_summary_parquet(
        data_dir=data_dir,
        raw_data_dir=raw_dir,
    )

    assert parquet_path == data_dir / "glms" / "lm_10x_summary.parquet"
    assert parquet_path.exists()

    out = pl.read_parquet(parquet_path)
    assert out.shape == (1, 6)
    assert out.schema["filing_date"] == pl.Date
    assert out.schema["cpr"] == pl.Date


def test_ensure_lm_10x_summary_parquet_uses_temp_csv_without_raw_data_dir(
    tmp_path,
    monkeypatch,
):
    data_dir = tmp_path / "data"
    seen = {}
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").touch()
    monkeypatch.delenv("RAW_DATA_DIR", raising=False)

    def fake_download(file_id: str, destination: str | Path) -> None:
        destination = Path(destination)
        seen["destination"] = destination
        destination.write_text(CSV_TEXT, encoding="utf-8")

    monkeypatch.setattr(downloads, "drive_download", fake_download)

    parquet_path = ensure_lm_10x_summary_parquet(data_dir=data_dir)

    assert parquet_path.exists()
    assert "destination" in seen
    assert seen["destination"].name == "lm_10x_summary.csv"
    assert data_dir.joinpath("glms", "lm_10x_summary.csv").exists() is False


@pytest.mark.parametrize("raw_dir", [None, "raw"])
def test_drive_limit_and_manual_retry(tmp_path, monkeypatch, raw_dir):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.delenv("RAW_DATA_DIR", raising=False)
    config = "DATA_DIR=data\n"
    if raw_dir:
        monkeypatch.setenv("RAW_DATA_DIR", "shell")
        config += f"RAW_DATA_DIR={raw_dir}\n"
    (tmp_path / ".env").write_text(config, encoding="utf-8")
    csv = tmp_path / (raw_dir or "data") / "glms/lm_10x_summary.csv"
    parquet = tmp_path / "data/glms/lm_10x_summary.parquet"

    def limit_download(file_id, destination):
        raise FileURLRetrievalError("download limit")

    monkeypatch.setattr(downloads, "drive_download", limit_download)
    with pytest.raises(RuntimeError, match="drive.google.com") as error:
        ensure_lm_10x_summary_parquet()
    assert str(csv) in str(error.value)
    assert not parquet.exists()
    csv.write_text(CSV_TEXT, encoding="utf-8")
    assert ensure_lm_10x_summary_parquet().absolute() == parquet
    assert pl.read_parquet(parquet)["cik"].to_list() == [1001]
    assert ensure_lm_10x_summary_parquet().absolute() == parquet
    assert not (tmp_path / "shell").exists()


@pytest.mark.parametrize("content", [None, "", "<html>Download limit reached</html>"])
def test_failed_refresh_preserves_cached_files(tmp_path, monkeypatch, content):
    raw = tmp_path / "raw"
    data = tmp_path / "data"
    csv = raw / "glms/lm_10x_summary.csv"
    csv.parent.mkdir(parents=True)
    csv.write_text(CSV_TEXT, encoding="utf-8")
    parquet = ensure_lm_10x_summary_parquet(data_dir=data, raw_data_dir=raw)
    original = parquet.read_bytes()

    def failed_download(file_id, destination):
        if content is not None:
            destination.write_text(content, encoding="utf-8")

    monkeypatch.setattr(downloads, "drive_download", failed_download)
    with pytest.raises(RuntimeError, match="download limit") as error:
        ensure_lm_10x_summary_parquet(data_dir=data, raw_data_dir=raw, overwrite=True)
    assert str(csv) in str(error.value)
    assert csv.read_text(encoding="utf-8") == CSV_TEXT
    assert parquet.read_bytes() == original


def test_projects_can_share_one_raw_download(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    data = tmp_path / "data"
    monkeypatch.setattr(
        downloads, "drive_download",
        lambda file_id, destination: destination.write_text(CSV_TEXT, encoding="utf-8"),
    )
    out = ensure_lm_10x_summary_parquet(data_dir=data, raw_data_dir=raw)
    assert out == data / "glms/lm_10x_summary.parquet"
    assert (raw / "glms/lm_10x_summary.csv").read_text() == CSV_TEXT
    assert not (data / "glms/lm_10x_summary.csv").exists()

    monkeypatch.setattr(downloads, "drive_download", lambda *a: pytest.fail("second download"))
    other = ensure_lm_10x_summary_parquet(data_dir=tmp_path / "other", raw_data_dir=raw)
    assert other != out
    assert pl.read_parquet(other).equals(pl.read_parquet(out))
