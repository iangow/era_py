import os

import polars as pl
import pytest

from era_pl import (
    ensure_lm_10x_summary_parquet,
    load_parquet,
    sec_get_index,
    sec_resolve_user_agent,
)


@pytest.fixture
def project(tmp_path, monkeypatch):
    nested = tmp_path / "notebooks"
    nested.mkdir()
    monkeypatch.chdir(nested)
    monkeypatch.delenv("PYTHON_DOTENV_DISABLED", raising=False)
    monkeypatch.delenv("ERA_TEST_ONLY", raising=False)
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "shell"))
    monkeypatch.setattr("era_py.downloads.drive_download", lambda *a: pytest.fail("download"))
    monkeypatch.setattr("era_pl.sec._sec_request", lambda *a, **kw: pytest.fail("SEC request"))
    (tmp_path / ".env").write_text(
        f"DATA_DIR={tmp_path / 'project'}\nERA_TEST_ONLY=local\n", encoding="utf-8"
    )
    for name in ("project", "shell", "explicit"):
        folder = tmp_path / name / "edgar"
        folder.mkdir(parents=True)
        pl.DataFrame({"source": [name]}).write_parquet(folder / "sec_index_2022q2.parquet")
    return tmp_path


def test_project_precedes_shell_without_changing_environment(project):
    assert load_parquet("sec_index_2022q2", "edgar").collect().item() == "project"
    assert sec_get_index(2022, 2).collect().item() == "project"
    path = project / "project" / "glms" / "lm_10x_summary.parquet"
    path.parent.mkdir()
    path.touch()
    assert ensure_lm_10x_summary_parquet() == path
    assert os.environ["DATA_DIR"] == str(project / "shell")
    assert "ERA_TEST_ONLY" not in os.environ


def test_explicit_directory_precedes_project(project):
    root = project / "explicit"
    result = load_parquet("sec_index_2022q2", "edgar", data_dir=root)
    assert result.collect().item() == "explicit"
    assert sec_get_index(2022, 2, data_dir=root).collect().item() == "explicit"


def test_nearest_file_is_read_on_each_call(project):
    def read():
        return load_parquet("sec_index_2022q2", "edgar").collect().item()

    assert read() == "project"
    local = project / "notebooks" / ".env"
    local.write_text("DATA_DIR=../explicit\n", encoding="utf-8")
    assert read() == "explicit"
    local.write_text("OTHER=1\n", encoding="utf-8")
    assert read() == "shell"


@pytest.mark.parametrize("disabled", ["1", "true", " YES ", "on", "t", "y"])
def test_disabled_dotenv_uses_shell(project, monkeypatch, disabled):
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", disabled)
    assert load_parquet("sec_index_2022q2", "edgar").collect().item() == "shell"
    assert sec_get_index(2022, 2).collect().item() == "shell"
    assert "ERA_TEST_ONLY" not in os.environ


def test_sec_user_agent_does_not_load_project_into_environment(project, monkeypatch):
    monkeypatch.delenv("DATA_DIR")
    monkeypatch.delenv("USER_AGENT", raising=False)
    (project / ".env").write_text("USER_AGENT=local\nDATA_DIR=../project\n", encoding="utf-8")
    assert sec_resolve_user_agent() == {"User-Agent": "local"}
    assert sec_resolve_user_agent("explicit") == {"User-Agent": "explicit"}
    assert "USER_AGENT" not in os.environ
    assert "DATA_DIR" not in os.environ
    assert load_parquet("sec_index_2022q2", "edgar").collect().item() == "project"
    monkeypatch.setenv("USER_AGENT", "shell")
    assert sec_resolve_user_agent() == {"User-Agent": "local"}
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    assert sec_resolve_user_agent() == {"User-Agent": "shell"}


def test_switch_projects_in_a_notebook(project, monkeypatch):
    other = project / "other"
    other.mkdir()
    (other / ".env").write_text("DATA_DIR=~/explicit\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(project))
    assert load_parquet("sec_index_2022q2", "edgar").collect().item() == "project"
    monkeypatch.chdir(other)
    assert load_parquet("sec_index_2022q2", "edgar").collect().item() == "explicit"


def test_missing_setting_still_requires_a_data_directory(project, monkeypatch):
    monkeypatch.delenv("DATA_DIR")
    (project / ".env").write_text("", encoding="utf-8")
    with pytest.raises(KeyError, match="DATA_DIR"):
        load_parquet("sec_index_2022q2", "edgar")
    with pytest.raises(ValueError, match="DATA_DIR"):
        ensure_lm_10x_summary_parquet()
