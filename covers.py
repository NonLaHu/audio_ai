#!/usr/bin/env python3
"""CLI tool to list and play audio files in Applio's assets/audios directory."""

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime

DEFAULT_PROJECT_DIR = os.path.dirname(os.path.abspath(os.path.realpath(__file__)))
DEFAULT_AUDIOS_DIR = os.path.join(DEFAULT_PROJECT_DIR, "assets", "audios")
AUDIO_EXTS = (".mp3", ".wav", ".flac", ".ogg", ".m4a", ".opus", ".aac")


def get_audio_files(audios_dir: str, covers_only: bool = False) -> list[str]:
    """Return sorted audio file paths inside audios_dir."""
    if not os.path.isdir(audios_dir):
        return []
    entries = []
    for name in os.listdir(audios_dir):
        full_path = os.path.join(audios_dir, name)
        if not os.path.isfile(full_path):
            continue
        if not name.lower().endswith(AUDIO_EXTS):
            continue
        if (
            covers_only
            and "_cover_" not in name.lower()
            and "_output" not in name.lower()
        ):
            continue
        entries.append(full_path)
    entries.sort(key=lambda p: os.path.basename(p).lower())
    return entries


def format_size(num_bytes: int) -> str:
    """Format byte size in human-readable units."""
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024 or unit == "GB":
            return f"{num_bytes:.1f} {unit}" if unit != "B" else f"{num_bytes} B"
        num_bytes /= 1024
    return f"{num_bytes:.1f} GB"


def cmd_list(audios_dir: str, covers_only: bool = False) -> int:
    """Print indexed table of audio files."""
    files = get_audio_files(audios_dir, covers_only=covers_only)
    if not files:
        print(f"No audio files found in {audios_dir}")
        return 0

    print(f"Audio files in {audios_dir}:")
    print(f"  {'#':<3} {'Name':<58} {'Size':>9}  {'Modified'}")
    print("  " + "-" * 86)
    for idx, path in enumerate(files, 1):
        stat = os.stat(path)
        mtime = datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M")
        name = os.path.basename(path)
        print(f"  {idx:<3} {name:<58} {format_size(stat.st_size):>9}  {mtime}")
    return 0


def resolve_target(files: list[str], target: str) -> str:
    """Resolve 1-based index or filename substring to a file path."""
    if target.isdigit():
        idx = int(target)
        if 1 <= idx <= len(files):
            return files[idx - 1]
        raise ValueError(f"Index {idx} out of range (1..{len(files)}).")

    needle = target.lower()
    matches = [p for p in files if needle in os.path.basename(p).lower()]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        names = ", ".join(os.path.basename(m) for m in matches)
        raise ValueError(f"Ambiguous name '{target}', matched: {names}")
    raise ValueError(f"No audio matching '{target}'. Run 'covers list' to see indexes.")


def cmd_play(audios_dir: str, target: str, covers_only: bool = False) -> int:
    """Play selected audio file using mpv."""
    if not shutil.which("mpv"):
        print("Error: 'mpv' is not installed or not in PATH.", file=sys.stderr)
        return 1

    files = get_audio_files(audios_dir, covers_only=covers_only)
    if not files:
        print(f"No audio files found in {audios_dir}", file=sys.stderr)
        return 1

    try:
        chosen = resolve_target(files, target)
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    print(f"Playing: {os.path.basename(chosen)}")
    proc = subprocess.run(["mpv", "--no-video", chosen])
    return proc.returncode


def parse_targets(files: list[str], specs: list[str]) -> list[str]:
    """Resolve index specs (e.g. '1-4,6') or partial names into unique file paths."""
    selected: list[str] = []
    seen: set[str] = set()
    for spec in specs:
        for part in spec.split(","):
            token = part.strip()
            if not token:
                continue
            if "-" in token and all(p.strip().isdigit() for p in token.split("-", 1)):
                start_s, end_s = (p.strip() for p in token.split("-", 1))
                start, end = int(start_s), int(end_s)
                if start < 1 or end < start or end > len(files):
                    raise ValueError(
                        f"Range '{token}' out of bounds (1..{len(files)})."
                    )
                for i in range(start, end + 1):
                    path = files[i - 1]
                    if path not in seen:
                        seen.add(path)
                        selected.append(path)
            else:
                path = resolve_target(files, token)
                if path not in seen:
                    seen.add(path)
                    selected.append(path)
    if not selected:
        raise ValueError("No matching files specified.")
    return selected


def cmd_path(audios_dir: str, target: str, covers_only: bool = False) -> int:
    """Print full path for selected index or name."""
    files = get_audio_files(audios_dir, covers_only=covers_only)
    try:
        chosen = resolve_target(files, target)
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1
    print(chosen)
    return 0


def cmd_rm(
    audios_dir: str,
    targets: list[str],
    covers_only: bool = False,
    force: bool = False,
) -> int:
    """Remove audio files matched by indices/ranges (e.g. 1-4,6) or names."""
    files = get_audio_files(audios_dir, covers_only=covers_only)
    if not files:
        print(f"No audio files found in {audios_dir}", file=sys.stderr)
        return 1

    try:
        to_delete = parse_targets(files, targets)
    except ValueError as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    print("Files to remove:")
    for path in to_delete:
        print(f"  - {os.path.basename(path)}")

    if not force:
        try:
            ans = input(f"Remove {len(to_delete)} file(s)? [y/N]: ").strip().lower()
        except EOFError:
            ans = ""
        if ans not in ("y", "yes"):
            print("Cancelled.")
            return 1

    for path in to_delete:
        os.remove(path)
        print(f"Removed: {os.path.basename(path)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="covers",
        description="List, play, and manage covers/audio files in assets/audios/.",
    )
    parser.add_argument(
        "--dir",
        default=os.environ.get("COVERS_DIR", DEFAULT_AUDIOS_DIR),
        help=f"Audio directory (default: {DEFAULT_AUDIOS_DIR})",
    )
    parser.add_argument(
        "-c",
        "--covers-only",
        action="store_true",
        help="Only show *_Cover_* and *_output* files.",
    )

    sub = parser.add_subparsers(dest="command")
    sub.add_parser("list", aliases=["ls"], help="List indexed audio files.")

    play_p = sub.add_parser("play", aliases=["p"], help="Play an audio file with mpv.")
    play_p.add_argument(
        "target", help="1-based index (from 'covers list') or partial name."
    )

    path_p = sub.add_parser("path", help="Print the full path of an audio file.")
    path_p.add_argument(
        "target", help="1-based index (from 'covers list') or partial name."
    )

    rm_p = sub.add_parser(
        "rm",
        aliases=["del"],
        help="Remove audio files by index, range (1-4,6), or name.",
    )
    rm_p.add_argument(
        "targets", nargs="+", help="Indices/ranges (e.g. 1-4,6) or partial names."
    )
    rm_p.add_argument(
        "-f",
        "--force",
        "-y",
        "--yes",
        action="store_true",
        help="Skip confirmation prompt.",
    )

    sub.add_parser("dir", help="Print the audio_ai project directory.")
    sub.add_parser(
        "cd", help="Change to the audio_ai project directory (via shell function)."
    )

    args = parser.parse_args()
    if args.command in (None, "list", "ls"):
        return cmd_list(args.dir, covers_only=args.covers_only)
    if args.command in ("play", "p"):
        return cmd_play(args.dir, args.target, covers_only=args.covers_only)
    if args.command == "path":
        return cmd_path(args.dir, args.target, covers_only=args.covers_only)
    if args.command in ("rm", "del"):
        return cmd_rm(
            args.dir, args.targets, covers_only=args.covers_only, force=args.force
        )
    if args.command == "dir":
        print(DEFAULT_PROJECT_DIR)
        return 0
    if args.command == "cd":
        print(DEFAULT_PROJECT_DIR)
        print(
            "Tip: reload your shell ('source ~/.bashrc') so 'covers cd' / 'cover cd' changes directory directly.",
            file=sys.stderr,
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
