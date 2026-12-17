"""Set up WRDS access or manage the tables listed in data_manifest.toml."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys


def _select(manifest, chapters):
    direct = manifest["chapters"]
    helpers = manifest.get("helpers", {})
    wanted = set()
    for chapter in chapters or direct:
        if chapter not in direct:
            raise ValueError(
                f"Unknown chapter {chapter!r}. Use a template name without .qmd."
            )
        wanted.update(direct[chapter])
        wanted.update(helpers.get(chapter, []))

    groups = []
    for group in manifest["wrds"]:
        tables = [name for name in group["tables"] if name in wanted]
        if not tables:
            continue
        if not all(re.fullmatch(r"\w+\.\w+", name) for name in tables):
            raise ValueError("Expected table names of the form schema.table.")
        # Allow column type overrides, never arbitrary update flags from a project.
        options = group.get("options", [])
        if options and (
            len(group["tables"]) != 1
            or len(options) % 2
            or any(flag != "--col-type" for flag in options[::2])
            or any(not re.fullmatch(r"\w+=\w+", value) for value in options[1::2])
        ):
            raise ValueError("Expected --col-type column=type for a single WRDS table.")
        groups.append((tables, options))
        wanted.difference_update(tables)
    if wanted:
        raise ValueError("No WRDS download defined for " + ", ".join(sorted(wanted)))
    return groups


def _db2pq(*args):
    return subprocess.run([sys.executable, "-m", "db2pq", *args]).returncode


def _check_data_dir(args, parser):
    from db2pq.inventory import data_dir_info

    try:
        info = data_dir_info()
    except (OSError, RuntimeError, ValueError):
        info = None
    if info is None or "\0" in info["data_dir"]:
        message = (
            "Cannot open DATA_DIR. Check the path in .env or choose a folder with\n"
            "  uv run era-data folder"
        )
    elif info["source"] == "cwd":
        if args.dry_run:
            print(
                "DATA_DIR is not set. Previewing paths in the current folder.",
                file=sys.stderr,
            )
            return
        message = (
            "DATA_DIR is not set.\n"
            "If you already have the data, choose your folder with\n"
            "  uv run era-data folder\n"
            "For a new download, add this line to .env in your templates folder.\n"
            "  DATA_DIR=./data"
        )
    elif not info["exists"] and Path(info["data_dir"]).exists():
        message = (
            f"DATA_DIR points to a file ({info['data_dir']}). "
            "Set DATA_DIR to a folder in .env or choose one with\n"
            "  uv run era-data folder"
        )
    else:
        return
    if args.json:
        message = json.dumps({"error": message})
    parser.exit(2, message + "\n")


def _classify_files(result):
    """Separate absent files from existing files that fetch must leave alone."""
    # db2pq.pq_check groups unreadable and absent files together in "missing".
    result["missing"] = []
    result["unreadable"] = []
    for row in result["tables"]:
        name = f"{row['schema']}.{row['table']}"
        path = Path(row["path"])
        if row["error"] or (
            not row["exists"] and (path.exists() or path.is_symlink())
        ):
            result["unreadable"].append(name)
        elif not row["exists"]:
            result["missing"].append(name)
    return result


def _show_check(result, chapters):
    folder = Path(result["data_dir"]).absolute()
    missing = result["missing"]
    unreadable = result["unreadable"]
    if result["ok"]:
        print(f"All required WRDS tables are present in {folder}.")
        return
    if len(missing) == 1:
        print(f"{missing[0]} was not found in {folder}.")
    elif missing:
        print(f"These WRDS tables were not found in {folder}.")
        for table in missing:
            print(f"  {table}")
    for table in unreadable:
        print(f"{table} is unreadable in {folder}. Fetch will leave it unchanged.")
    if missing:
        print("\nIf you think you already have the data, choose the folder with")
        print("  uv run era-data folder")
        print("Otherwise, download the missing tables with")
        command = ["uv", "run", "era-data", "fetch"]
        for chapter in chapters or []:
            command.extend(["--chapter", chapter])
        print(f"  {shlex.join(command)}")


def _setup(parser):
    """Save a missing password locally without connecting to WRDS."""
    from getpass import GetPassWarning
    import warnings

    from db2pq import credentials
    from pgtoolkit.errors import ParseError
    from psycopg import ProgrammingError

    try:
        username = credentials.get_wrds_username()
    except ValueError:
        parser.error("Set WRDS_ID in your project's .env file first.")

    try:
        if credentials.has_pgpass_password(credentials.get_wrds_conninfo(username)):
            print("A WRDS password entry already exists. Nothing changed.")
            return 0
        if not credentials.is_interactive():
            parser.error("Prompts are disabled. Check DB2PQ_NONINTERACTIVE.")
        if sys.stdin is None or not sys.stdin.isatty():
            parser.error("Run era-data setup in a terminal to enter your password.")
        with warnings.catch_warnings():
            # Don't let getpass fall back to visible input.
            warnings.simplefilter("error", GetPassWarning)
            credentials.ensure_wrds_credentials(username)
    except (GetPassWarning, credentials.PromptUnavailableError):
        parser.error("Unable to prompt privately. Run era-data setup in a terminal.")
    except (OSError, ValueError, ParseError, ProgrammingError):
        # A parser exception can contain a line from the password file.
        parser.error("Check WRDS_ID, the PostgreSQL password file and its permissions.")
    except KeyboardInterrupt:
        parser.exit(130, "\nSetup cancelled.\n")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "command",
        choices=["setup", "folder", "doctor", "fetch", "update", "check"],
        help=(
            "setup saves a missing WRDS password, folder sets DATA_DIR interactively, "
            "doctor reports local settings and credential availability, fetch downloads "
            "missing tables, update also refreshes older tables, "
            "and check inspects local files offline."
        ),
    )
    parser.add_argument(
        "--chapter",
        action="append",
        metavar="NAME",
        help="Template name for fetch, update or check. Repeat for several. Default: all.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview fetch or update without contacting WRDS.",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print doctor or check results as JSON."
    )
    parser.add_argument(
        "--manual", action="store_true", help="Type the path for folder instead of using a dialog."
    )
    args = parser.parse_args(argv)
    if args.manual and args.command != "folder":
        parser.error("--manual requires folder")
    if args.chapter and args.command in ("setup", "doctor", "folder"):
        parser.error("--chapter requires fetch, update or check")
    if args.json and args.command not in ("doctor", "check"):
        parser.error("--json requires doctor or check")
    if args.dry_run and args.command not in ("fetch", "update"):
        parser.error("--dry-run requires fetch or update")

    try:
        if args.command == "setup":
            return _setup(parser)

        from db2pq.inventory import pq_check

        if sys.version_info >= (3, 11):
            import tomllib
        else:
            import tomli as tomllib
    except ImportError:
        parser.error('Install the WRDS extra with pip install "era-py[wrds]".')

    if args.command == "doctor":
        return _db2pq("doctor", "--json") if args.json else _db2pq("doctor")

    try:
        with Path("data_manifest.toml").open("rb") as f:
            groups = _select(tomllib.load(f), args.chapter)
    except FileNotFoundError:
        parser.error(
            "Run era-data in the project directory containing data_manifest.toml."
        )
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(f"Invalid data_manifest.toml: {exc}")

    tables = [name for names, _ in groups for name in names]
    if args.command == "folder":
        from ._folder import choose_folder

        try:
            return choose_folder(tables, manual=args.manual)
        except (EOFError, KeyboardInterrupt):
            parser.exit(130, "\nFolder selection cancelled.\n")
        except (OSError, UnicodeError, RuntimeError):
            parser.error("Check the folder path and whether the project's .env is writable.")
        except ValueError as exc:
            parser.error(str(exc))

    if not tables:
        if args.json:
            print(json.dumps({**pq_check([]), "unreadable": []}))
        else:
            print("No WRDS tables required.")
        return 0

    _check_data_dir(args, parser)
    status = 0
    if args.command in ("check", "fetch"):
        result = _classify_files(pq_check(tables))
        if args.command == "check":
            if args.json:
                print(json.dumps(result, indent=2))
            else:
                _show_check(result, args.chapter)
            return 0 if result["ok"] else 1

        missing = set(result["missing"])
        for table in result["unreadable"]:
            print(
                f"Unreadable, left unchanged: {table} in {result['data_dir']}",
                file=sys.stderr,
            )
            status = 1
        if not missing and not status:
            print("All required WRDS tables are present.")
        groups = [([t for t in names if t in missing], opts) for names, opts in groups]

    flags = ["--dry-run"] if args.dry_run else []
    for names, options in groups:
        if names:
            code = _db2pq("update", *names, *options, *flags)
            if code not in (0, 1):
                return code
            status = max(status, code)
    return status
