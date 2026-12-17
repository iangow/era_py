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


@pytest.fixture
def password_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in ("WRDS_ID", "WRDS_USER", "WRDS_PASSWORD", "DB2PQ_NONINTERACTIVE",
                "PYTHON_DOTENV_DISABLED", "DATA_DIR"):
        monkeypatch.delenv(key, raising=False)
    (tmp_path / ".env").write_text("WRDS_ID=student\nPGPASSFILE=pgpass\n")
    monkeypatch.setenv("PGPASSFILE", str(tmp_path / "unused"))
    monkeypatch.setattr("sys.stdin", Mock(isatty=lambda: True))
    monkeypatch.setattr("psycopg.connect", lambda *a, **kw: pytest.fail("Connected"))
    return tmp_path / "pgpass"


def test_setup_saves_once_without_a_manifest(password_file, monkeypatch, capsys):
    import sys
    from db2pq.credentials import find_pgpass_entry, get_wrds_conninfo

    prompt = Mock(return_value="test-only-secret")
    monkeypatch.setattr("getpass.getpass", prompt)
    assert cli.main(["setup"]) == 0
    assert find_pgpass_entry(get_wrds_conninfo("student")).password == prompt.return_value
    if sys.platform != "win32":
        assert password_file.stat().st_mode & 0o077 == 0
    before = password_file.read_bytes()
    monkeypatch.setattr("sys.stdin", None)
    assert cli.main(["setup"]) == 0
    prompt.assert_called_once()
    assert password_file.read_bytes() == before
    assert not password_file.with_name("unused").exists()
    out, err = capsys.readouterr()
    assert "already exists" in out and not err
    assert prompt.return_value not in out


@pytest.mark.parametrize("case", ["no-id", "disabled", "pipe", "invalid", "echo", "eof"])
def test_setup_fails_safely(password_file, monkeypatch, capsys, case):
    from getpass import GetPassWarning
    import warnings

    def prompt(*args):
        if case == "echo":
            warnings.warn("test-only-secret", GetPassWarning)
        if case == "eof":
            raise EOFError()
        pytest.fail("Unexpected credential prompt")

    monkeypatch.setattr("getpass.getpass", prompt)
    if case == "no-id":
        password_file.with_name(".env").write_text("PGPASSFILE=pgpass\n")
    elif case == "disabled":
        monkeypatch.setenv("DB2PQ_NONINTERACTIVE", "1")
    elif case == "pipe":
        monkeypatch.setattr("sys.stdin", Mock(isatty=lambda: False))
    elif case == "invalid":
        password_file.write_text("test-only-secret\n")
        password_file.chmod(0o600)

    with pytest.raises(SystemExit) as exc:
        cli.main(["setup"])
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    assert not out and err and "test-only-secret" not in err
    if case == "invalid":
        assert password_file.read_text() == "test-only-secret\n"
    else:
        assert not password_file.exists()


@pytest.mark.parametrize("flags", [["--chapter", "pead"], ["--json"], ["--dry-run"]])
def test_setup_rejects_download_options(flags, password_file):
    with pytest.raises(SystemExit) as exc:
        cli.main(["setup", *flags])
    assert exc.value.code == 2
    assert not password_file.exists()


@pytest.mark.parametrize("flags", [[], ["--json"]])
def test_doctor_passes_through_without_a_manifest(password_file, flags, update):
    update.return_value = 2
    assert cli.main(["doctor", *flags]) == 2
    update.assert_called_once_with("doctor", *flags)


def test_doctor_reports_local_settings_without_secrets(password_file, monkeypatch, capfd):
    monkeypatch.setenv("WRDS_PASSWORD", "test-only-secret")
    assert cli.main(["doctor", "--json"]) == 0
    out, err = capfd.readouterr()
    assert not err and "test-only-secret" not in out
    info = json.loads(out)
    assert info["wrds_id_set"] and info["wrds_password_env_set"]
    assert not info["wrds_pgpass_entry"] and not password_file.exists()


@pytest.mark.parametrize("flags", [["--chapter", "pead"], ["--dry-run"]])
def test_doctor_rejects_download_options(flags, update):
    with pytest.raises(SystemExit) as exc:
        cli.main(["doctor", *flags])
    assert exc.value.code == 2
    update.assert_not_called()


@pytest.mark.parametrize("action", ["check", "fetch", "update"])
def test_data_dir_guidance(project, action, update, capsys, monkeypatch):
    monkeypatch.delenv("DATA_DIR")
    with pytest.raises(SystemExit) as exc:
        cli.main([action, "--chapter", "pead"])
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    assert not out and "DATA_DIR is not set" in err and "DATA_DIR=./data" in err
    assert ".env" in err and "uv run era-data folder" in err and not project.exists()
    update.assert_not_called()


def test_check_missing_relative_folder(project, monkeypatch, capsys):
    monkeypatch.setenv("DATA_DIR", "./data")
    assert cli.main(["check", "--chapter", "pead"]) == 1
    out = capsys.readouterr().out
    assert str(project) in out and "crsp.dsi" in out and "comp.fundq" not in out
    assert "uv run era-data folder" in out and "uv run era-data fetch --chapter pead" in out
    assert not project.exists()


def test_check_reports_just_one_missing_table(project, capsys):
    present(project, "comp.funda")
    assert cli.main(["check", "--chapter", "other"]) == 1
    out = capsys.readouterr().out
    assert f"comp.fundq was not found in {project}" in out
    assert "uv run era-data folder" in out
    assert "uv run era-data fetch --chapter other" in out
    present(project, "comp.fundq")
    assert cli.main(["check", "--chapter", "other"]) == 0
    out = capsys.readouterr().out
    assert f"present in {project}" in out and "uv run era-data" not in out


def test_check_unreadable_only_does_not_suggest_fetch(project, capsys):
    present(project, "comp.funda")
    present(project, "comp.fundq").write_bytes(b"")
    assert cli.main(["check", "--chapter", "other"]) == 1
    out = capsys.readouterr().out
    assert "comp.fundq is unreadable" in out and "uv run era-data fetch" not in out


def test_check_preserves_multiple_chapters_and_whole_book(project, capsys):
    for flags in [[], ["--chapter", "other", "--chapter", "pead"]]:
        assert cli.main(["check", *flags]) == 1
        assert capsys.readouterr().out.splitlines()[-1].split() == [
            "uv", "run", "era-data", "fetch", *flags
        ]


def test_reject_file_as_data_directory(project, capsys):
    project.write_bytes(b"unchanged")
    with pytest.raises(SystemExit) as exc:
        cli.main(["check", "--json"])
    assert exc.value.code == 2
    out, err = capsys.readouterr()
    assert not out and "points to a file" in json.loads(err)["error"]
    assert project.read_bytes() == b"unchanged"


@pytest.fixture
def folder_project(project, monkeypatch):
    for key in ("PYTHON_DOTENV_DISABLED", "DB2PQ_NONINTERACTIVE", "DATA_DIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("sys.stdin", Mock(isatty=lambda: True))
    return project.parent / ".env"


def test_folder_then_check(folder_project, monkeypatch, capsys):
    from dotenv import dotenv_values

    folder_project.write_text("# local settings\nWRDS_ID=student\nDATA_DIR=./old\n")
    target = folder_project.parent / "A student's data"
    present(target, "comp.funda")
    present(target, "comp.fundq")
    picker = Mock(return_value=str(target))
    monkeypatch.setattr("era_data._folder._choose", picker)
    monkeypatch.setattr("builtins.input", lambda _: "y")
    assert cli.main(["check", "--chapter", "other"]) == 1
    picker.assert_not_called()
    assert cli.main(["folder"]) == 0
    picker.assert_called_once()
    out = capsys.readouterr().out
    assert "Found 2 of the book's 4 WRDS files" in out and "WRDS_ID" not in out
    assert folder_project.read_text().startswith("# local settings\nWRDS_ID=student\n")
    assert dotenv_values(folder_project)["DATA_DIR"] == target.as_posix()
    assert cli.main(["check", "--chapter", "other"]) == 0


@pytest.mark.parametrize("flags", [[], ["--manual"]])
def test_folder_typed_path_creates_env(folder_project, monkeypatch, flags):
    from dotenv import dotenv_values

    picker = Mock(return_value=None)
    monkeypatch.setattr("era_data._folder._choose", picker)
    monkeypatch.setattr("builtins.input", Mock(side_effect=[".", "yes"]))
    assert cli.main(["folder", *flags]) == 0
    assert picker.call_count == (0 if flags else 1)
    assert dotenv_values(folder_project) == {"DATA_DIR": folder_project.parent.as_posix()}


def test_folder_picker_cancel_and_no_display(folder_project, monkeypatch):
    from era_data import _folder

    dialog = pytest.importorskip("tkinter.filedialog")
    from tkinter import TclError

    picker = Mock(side_effect=["", TclError("no display")])
    monkeypatch.setattr(dialog, "askdirectory", picker)
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("Prompt after cancel"))
    assert cli.main(["folder"]) == 0
    assert picker.call_args.kwargs["mustexist"] is True
    assert not folder_project.exists()
    assert _folder._choose(folder_project.parent) is None


def test_folder_can_fix_invalid_path(folder_project, monkeypatch, capsys):
    folder_project.write_text("DATA_DIR=./bad\x00path\n")
    with pytest.raises(SystemExit) as exc:
        cli.main(["check", "--json"])
    assert exc.value.code == 2
    assert "uv run era-data folder" in json.loads(capsys.readouterr().err)["error"]
    monkeypatch.setattr("builtins.input", Mock(side_effect=[".", "yes"]))
    assert cli.main(["folder", "--manual"]) == 0
    assert cli.main(["check"]) == 1


def test_folder_preserves_linked_settings(folder_project, monkeypatch):
    original = folder_project.with_name("other.env")
    original.write_text("DATA_DIR=./old\n")
    try:
        folder_project.symlink_to(original)
    except OSError:
        pytest.skip("Creating symlinks is unavailable")
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("Unexpected prompt"))
    with pytest.raises(SystemExit) as exc:
        cli.main(["folder", "--manual"])
    assert exc.value.code == 2 and folder_project.is_symlink()
    assert original.read_text() == "DATA_DIR=./old\n"


@pytest.mark.parametrize("reply", ["", "n", "no"])
def test_folder_requires_confirmation(folder_project, monkeypatch, reply):
    before = b"WRDS_ID=student\nDATA_DIR=./old\n"
    folder_project.write_bytes(before)
    monkeypatch.setattr("builtins.input", Mock(side_effect=[".", reply]))
    assert cli.main(["folder", "--manual"]) == 0
    assert folder_project.read_bytes() == before


@pytest.mark.parametrize("case", ["pipe", "disabled", "no-dotenv", "file"])
def test_folder_rejects_unsafe_input(folder_project, monkeypatch, case):
    monkeypatch.setattr("era_data._folder._choose", lambda _: pytest.fail("Opened dialog"))
    args = ["folder"]
    if case == "pipe":
        monkeypatch.setattr("sys.stdin", Mock(isatty=lambda: False))
    elif case == "disabled":
        monkeypatch.setenv("DB2PQ_NONINTERACTIVE", "1")
    elif case == "no-dotenv":
        monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    else:
        args.append("--manual")
        monkeypatch.setattr("builtins.input", lambda _: "data_manifest.toml")
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2
    assert not folder_project.exists()


@pytest.mark.parametrize("args", [
    ["folder", "--json"], ["folder", "--dry-run"], ["folder", "--chapter", "pead"],
    ["check", "--manual"],
])
def test_folder_rejects_incompatible_options(folder_project, args):
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2
    assert not folder_project.exists()
