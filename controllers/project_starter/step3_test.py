import sys
from math import atan2, sin, cos
from statistics import mean, pstdev
from pathlib import Path
sys.path.insert(0, "controllers/project_starter")
from occupancy_grid import OccupancyGrid
from localization import StudentLocalizer

grid = OccupancyGrid.from_files(Path("maps/building_map.yaml"))
loc = StudentLocalizer((-3.2, -2.2, 0.0))
loc.initialize(grid)

ps = loc.particles
xs, ys = [p.x for p in ps], [p.y for p in ps]
print("count:", len(ps))
print("weights sum to:", round(sum(p.weight for p in ps), 6))
print("mean x, y:", round(mean(xs), 2), round(mean(ys), 2))
print("std  x, y:", round(pstdev(xs), 2), round(pstdev(ys), 2))
print("particles inside walls:", sum(grid.world_occupied(p.x, p.y) for p in ps))
print("mean heading:", round(atan2(sum(sin(p.theta) for p in ps),
                                   sum(cos(p.theta) for p in ps)), 3))