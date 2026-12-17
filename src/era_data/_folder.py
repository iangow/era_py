"""Interactive selection of the templates project's local data folder."""

import os
from pathlib import Path
import sys

from dotenv import find_dotenv, set_key


def _choose(initial):
    """An empty string means Cancel. None means no graphical picker is available."""
    try:
        from tkinter import TclError, filedialog
    except ImportError:
        return None
    try:
        return filedialog.askdirectory(
            title="Choose the data folder for the chapter templates",
            initialdir=str(initial),
            mustexist=True,
        ) or ""
    except TclError:
        return None


def choose_folder(tables, *, manual=False):
    from db2pq.credentials import is_interactive
    from db2pq.inventory import data_dir_info

    env = Path.cwd() / ".env"
    if env.is_symlink() or (env.exists() and not env.is_file()):
        raise ValueError("Please edit DATA_DIR manually. This .env is a link or special file.")
    if sys.stdin is None or not sys.stdin.isatty() or not is_interactive():
        raise ValueError("Run era-data folder in an interactive terminal with prompts enabled.")
    disabled = os.getenv("PYTHON_DOTENV_DISABLED", "").strip().lower()
    if disabled in {"1", "true", "yes", "on", "t", "y"}:
        raise ValueError("Enable .env files by unsetting PYTHON_DOTENV_DISABLED first.")

    initial = Path.cwd()
    try:
        info = data_dir_info()
    except (OSError, RuntimeError, ValueError):
        print("Cannot open the current DATA_DIR.")
    else:
        if info["source"] != "cwd" and "\0" not in info["data_dir"]:
            current = Path(info["data_dir"]).absolute()
            print(f"Current DATA_DIR is {current}.")
            if info["exists"]:
                initial = current
    print("Choose the folder where you saved your data, usually called 'data'.")
    selected = None if manual else _choose(initial)
    if selected is None:
        selected = input("Enter the folder path, or press Enter to cancel: ").strip()
    if not selected:
        print("No changes made.")
        return 0

    folder = Path(selected).expanduser().absolute()
    if not folder.is_dir():
        raise ValueError("Choose an existing folder. No changes made.")
    value = folder.as_posix()
    if any(s in value for s in ("\n", "\r", "${")):
        raise ValueError("This path cannot be saved in .env. No changes made.")

    # Check filenames only. A new download destination can be empty.
    files = (folder / f"{name.replace('.', '/')}.parquet" for name in tables)
    count = sum(path.is_file() for path in files)
    print(f"Found {count} of the book's {len(tables)} WRDS files in {folder}.")
    if tables and not count:
        print("If you downloaded the data before, check that you chose the right folder.")
    if not env.exists() and find_dotenv(usecwd=True):
        print("Creating this .env will hide settings from a parent folder's .env.")
    print(f"DATA_DIR={value}")
    if input(f"Save this setting in {env}? [y/N] ").strip().lower() not in {"y", "yes"}:
        print("No changes made.")
        return 0

    set_key(env, "DATA_DIR", value)
    print("Saved DATA_DIR. Repeat the check for your chapter.")
    return 0
