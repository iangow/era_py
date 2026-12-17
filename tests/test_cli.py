"""Offline tests for the reader's WRDS commands."""

import json
from unittest.mock import Mock, call

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from era_data import cli

pytest.importorskip("db2pq")


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    (tmp_path / "data_manifest.toml").write_text(
        """
[[wrds]]
tables = ["crsp.ccmxpf_lnkhist"]
options = ["--col-type", "lpermno=int32", "--col-type", "lpermco=int32"]
[[wrds]]
tables = ["comp.funda", "crsp.dsi", "comp.fundq"]
[chapters]
pead = ["comp.funda", "crsp.ccmxpf_lnkhist"]
other = ["comp.funda", "comp.fundq"]
intro = []
[helpers]
pead = ["crsp.dsi"]
""",
        encoding="utf-8",
    )
    return tmp_path / "data"


@pytest.fixture
def update(monkeypatch):
    runner = Mock(return_value=0)
    monkeypatch.setattr(cli, "_db2pq", runner)
    return runner


def present(data, name):
    schema, table = name.split(".")
    path = data / schema / f"{table}.parquet"
    path.parent.mkdir(exist_ok=True, parents=True)
    pq.write_table(pa.table({"x": [1]}), path)
    return path


link = call(
    "update",
    "crsp.ccmxpf_lnkhist",
    "--col-type",
    "lpermno=int32",
    "--col-type",
    "lpermco=int32",
)


def test_fetch_whole_book_then_repeat(project, update):
    assert cli.main(["fetch"]) == 0
    assert update.call_args_list == [
        link,
        call("update", "comp.funda", "crsp.dsi", "comp.fundq"),
    ]
    update.reset_mock()
    for table in ("crsp.ccmxpf_lnkhist", "comp.funda", "crsp.dsi", "comp.fundq"):
        present(project, table)
    assert cli.main(["fetch"]) == 0
    update.assert_not_called()


def test_fetch_partial_chapter_includes_helper(project, update):
    present(project, "comp.funda")
    assert cli.main(["fetch", "--chapter", "pead"]) == 0
    assert update.call_args_list == [link, call("update", "crsp.dsi")]


def test_fetch_leaves_unreadable_files_alone(project, update, capsys):
    path = present(project, "comp.funda")
    path.write_bytes(b"unreadable")
    assert cli.main(["fetch", "--chapter", "other"]) == 1
    assert "Unreadable" in capsys.readouterr().err
    assert path.read_bytes() == b"unreadable"
    update.assert_called_once_with("update", "comp.fundq")


def test_update_includes_present_and_deduplicates_chapters(project, update):
    present(project, "comp.funda")
    assert cli.main(["update", "--chapter", "other", "--chapter", "pead"]) == 0
    assert update.call_args_list == [
        link,
        call("update", "comp.funda", "crsp.dsi", "comp.fundq"),
    ]


@pytest.mark.parametrize("command", ["update", "fetch"])
def test_dry_run_does_not_write(project, command, capfd):
    assert cli.main([command, "--dry-run", "--chapter", "pead"]) == 0
    out = capfd.readouterr().out
    assert out.count("planned") == 3
    assert "crsp.dsi" in out and "comp.fundq" not in out
    assert not project.exists()


def test_check_reports_missing_and_unreadable_separately(project, capfd):
    present(project, "comp.funda")
    present(project, "crsp.dsi").write_bytes(b"")
    assert cli.main(["check", "--json", "--chapter", "pead"]) == 1
    report = json.loads(capfd.readouterr().out)
    assert report["present"] == ["comp.funda"]
    assert report["missing"] == ["crsp.ccmxpf_lnkhist"]
    assert report["unreadable"] == ["crsp.dsi"]


def test_no_wrds_inputs(project, update, monkeypatch, capsys):
    monkeypatch.delenv("DATA_DIR")
    assert cli.main(["check", "--chapter", "intro", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["tables"] == []
    assert cli.main(["fetch", "--chapter", "intro"]) == 0
    update.assert_not_called()


def test_failures(project, update):
    update.side_effect = [1, 0]
    assert cli.main(["update"]) == 1
    update.reset_mock()
    update.side_effect = [2]
    assert cli.main(["update"]) == 2
    assert update.call_count == 1


@pytest.mark.parametrize(
    "args",
    [
        ["fetch", "--chapter", "typo"],
        ["update", "--json"],
        ["check", "--dry-run"],
        ["fetch"],
    ],
)
def test_reject_bad_inputs(project, update, monkeypatch, args):
    monkeypatch.delenv("DATA_DIR")
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2
    update.assert_not_called()


def test_no_manifest(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        cli.main(["fetch"])
    assert "data_manifest.toml" in capsys.readouterr().err


@pytest.mark.parametrize(
    "bad_options", [["--force"], ["--data-dir", "elsewhere"], ["--col-type", "invalid"]]
)
def test_manifest_cannot_override_download_options(bad_options):
    manifest = {
        "chapters": {"one": ["comp.funda"]},
        "wrds": [{"tables": ["comp.funda"], "options": bad_options}],
    }
    with pytest.raises(ValueError, match="col-type"):
        cli._select(manifest, None)


def test_missing_download_definition():
    with pytest.raises(ValueError, match="crsp.dsi"):
        cli._select(
            {"chapters": {"one": []}, "helpers": {"one": ["crsp.dsi"]}, "wrds": []},
            None,
        )
