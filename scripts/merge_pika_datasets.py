#!/usr/bin/env python3
"""Merge Pika episode directories into one continuously numbered dataset."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path


WORKSPACE_ROOT = Path("/inspire/hdd/project/robot-dna/baojiachun-CZXS25130063/lirui")
DEFAULT_SOURCES = (
    WORKSPACE_ROOT / "home/ubuntu/Documents/CodeField/zehao/lirui/new_dataset/place_tissue_clipped",
    WORKSPACE_ROOT / "home/ubuntu/Documents/CodeField/zehao/lirui/new_dataset/place_small_tissue_clipped",
)
DEFAULT_OUTPUT = WORKSPACE_ROOT / "place_tissue_merged"
EPISODE_PATTERN = re.compile(r"^episode(\d+)$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        dest="sources",
        action="append",
        type=Path,
        help="Source dataset directory; repeat for multiple datasets.",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--mode",
        choices=("symlink", "copy"),
        default="symlink",
        help="Use relative symlinks by default, or physically copy all episode data.",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def find_episodes(source: Path) -> list[tuple[int, Path]]:
    if not source.is_dir():
        raise FileNotFoundError(f"Source dataset does not exist: {source}")

    episodes = []
    for path in source.iterdir():
        match = EPISODE_PATTERN.fullmatch(path.name)
        if match is not None and path.is_dir():
            episodes.append((int(match.group(1)), path))
    episodes.sort(key=lambda item: item[0])
    if not episodes:
        raise RuntimeError(f"No episode directories found in {source}")
    return episodes


def build_plan(sources: list[Path]) -> list[dict]:
    plan = []
    output_index = 0
    for source in sources:
        for source_index, episode_path in find_episodes(source):
            plan.append(
                {
                    "output_episode": f"episode{output_index}",
                    "source_dataset": str(source.resolve()),
                    "source_episode": f"episode{source_index}",
                    "source_path": str(episode_path.resolve()),
                }
            )
            output_index += 1
    return plan


def materialize(plan: list[dict], output: Path, mode: str) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(
            f"Output already exists: {output}. Remove or rename it explicitly before rerunning."
        )

    output_parent = output.parent.resolve()
    output_parent.mkdir(parents=True, exist_ok=True)
    staging = output_parent / f".{output.name}.tmp.{os.getpid()}"
    staging.mkdir()
    try:
        for item in plan:
            destination = staging / item["output_episode"]
            source_path = Path(item["source_path"])
            if mode == "symlink":
                relative_source = os.path.relpath(source_path, start=output_parent / output.name)
                destination.symlink_to(relative_source, target_is_directory=True)
            else:
                shutil.copytree(source_path, destination)

        manifest = {
            "mode": mode,
            "episode_count": len(plan),
            "episodes": plan,
        }
        (staging / "merge_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        staging.rename(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> int:
    args = parse_args()
    sources = [path.resolve() for path in (args.sources or DEFAULT_SOURCES)]
    output = args.output.resolve()
    plan = build_plan(sources)

    print(f"Sources: {len(sources)}")
    for source in sources:
        count = sum(1 for item in plan if item["source_dataset"] == str(source))
        print(f"  {source}: {count} episodes")
    print(f"Output: {output}")
    print(f"Mode: {args.mode}")
    print(f"Total episodes: {len(plan)}")

    if not args.dry_run:
        materialize(plan, output, args.mode)
        print(f"Merged dataset created: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
