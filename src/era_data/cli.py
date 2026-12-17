"""Fetch, update or check the WRDS tables listed in a project's data_manifest.toml."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "command",
        choices=["fetch", "update", "check"],
        help=(
            "fetch downloads missing tables, update also refreshes older tables, "
            "and check inspects local files offline."
        ),
    )
    parser.add_argument(
        "--chapter",
        action="append",
        metavar="NAME",
        help="Template name, e.g. pead. Repeat for several. Default: all.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview fetch or update without contacting WRDS.",
    )
    parser.add_argument(
        "--json", action="store_true", help="Print check results as JSON."
    )
    args = parser.parse_args(argv)
    if args.json and args.command != "check":
        parser.error("--json requires check")
    if args.dry_run and args.command == "check":
        parser.error("check is already offline")

    try:
        from db2pq.inventory import data_dir_info, pq_check

        if sys.version_info >= (3, 11):
            import tomllib
        else:
            import tomli as tomllib
    except ImportError:
        parser.error('Install the WRDS extra with pip install "era-py[wrds]".')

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
    if not tables:
        if args.json:
            print(json.dumps({**pq_check([]), "unreadable": []}))
        else:
            print("No WRDS tables required.")
        return 0

    if data_dir_info()["source"] == "cwd" and not args.dry_run:
        parser.error("Set DATA_DIR in your project's .env file first.")
    if args.command == "check":
        flags = ["--json"] if args.json else []
        return _db2pq("check", *tables, *flags)

    status = 0
    if args.command == "fetch":
        # pq_check groups absent and unreadable files together in "missing".
        # Only submit absent files to db2pq update.
        missing = set()
        for row in pq_check(tables)["tables"]:
            name = f"{row['schema']}.{row['table']}"
            path = Path(row["path"])
            if row["error"] or (
                not row["exists"] and (path.exists() or path.is_symlink())
            ):
                print(f"Unreadable, left unchanged: {path}", file=sys.stderr)
                status = 1
            elif not row["exists"]:
                missing.add(name)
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
