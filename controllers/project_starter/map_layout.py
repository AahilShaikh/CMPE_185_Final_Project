"""Select which map layout (files + start/kidnap data) the controllers use.

The Webots world passes ``--layout NAME`` through ``controllerArgs`` so the
controller and the Supervisor always load the same map as the world they run
in.  With no argument, ``map.default_layout`` from project_config.json is used,
which is the original symmetric world.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MapLayout:
    name: str
    metadata_file: Path
    grid_file: Path
    waypoints_file: Path


def layout_name_from_args(argv: list[str], default: str) -> str:
    for index, arg in enumerate(argv):
        if arg == "--layout" and index + 1 < len(argv):
            return argv[index + 1]
        if arg.startswith("--layout="):
            return arg.split("=", 1)[1]
    return default


def resolve_layout(config: dict, project_root: Path, argv: list[str] | None = None) -> MapLayout:
    map_cfg = config["map"]
    layouts = map_cfg.get("layouts")
    if not layouts:  # old config format: single layout
        return MapLayout(
            "default",
            project_root / map_cfg["metadata_file"],
            project_root / map_cfg["grid_file"],
            project_root / map_cfg["waypoints_file"],
        )
    name = layout_name_from_args(sys.argv[1:] if argv is None else argv, map_cfg.get("default_layout", "symmetric"))
    if name not in layouts:
        raise KeyError(f"Unknown layout '{name}'. Available: {', '.join(layouts)}")
    entry = layouts[name]
    return MapLayout(
        name,
        project_root / entry["metadata_file"],
        project_root / entry["grid_file"],
        project_root / entry["waypoints_file"],
    )
