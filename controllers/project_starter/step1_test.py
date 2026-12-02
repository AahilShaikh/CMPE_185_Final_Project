import sys
from pathlib import Path
sys.path.insert(0, "controllers/project_starter")
from occupancy_grid import OccupancyGrid
from localization import StudentLocalizer

grid = OccupancyGrid.from_files(Path("maps/building_map.yaml"))
loc = StudentLocalizer((-3.2, -2.2, 0.0))
loc.initialize(grid)

for name, (x, y) in {"HOME": (-3.2, -2.2), "west wall": (-3.95, 0.0),
                     "room center": (-2.0, -1.8), "corridor center": (0.0, 0.0)}.items():
    row, col = grid.world_to_cell(x, y)
    print(name, loc.distance_field[row][col])

for name, (x, y) in {"west wall": (-3.95, 0.0), "HOME": (-3.2, -2.2),
                     "corridor center": (0.0, 0.0)}.items():
    row, col = grid.world_to_cell(x, y)
    print(name, "distance", round(loc.distance_field[row][col], 2),
          "log score", round(loc.log_likelihood_field[row][col], 3))