import sys
from math import atan2, sin, cos
from statistics import mean, pstdev
from pathlib import Path
sys.path.insert(0, "controllers/project_starter")
from occupancy_grid import OccupancyGrid
from localization import StudentLocalizer

grid = OccupancyGrid.from_files(Path("maps/building_map.yaml"))

def summary(loc):
    ps = loc.particles
    xs, ys = [p.x for p in ps], [p.y for p in ps]
    heading = atan2(sum(sin(p.theta) for p in ps), sum(cos(p.theta) for p in ps))
    return (round(mean(xs), 3), round(mean(ys), 3),
            round(pstdev(xs), 3), round(pstdev(ys), 3), round(heading, 3))

def tight():   # every particle starts exactly at HOME, so only the noise spreads them
    loc = StudentLocalizer((-3.2, -2.2, 0.0), initial_position_std=0.0, initial_heading_std=0.0)
    loc.initialize(grid)
    return loc

# A: drive 1 m straight (333 steps of 3 mm)
loc = tight()
for _ in range(333): loc._predict(0.003, 0.0)
print("A straight:", summary(loc))

# B: turn in place by 1.76 rad (100 steps)
loc = tight()
for _ in range(100): loc._predict(0.0, 0.0176)
print("B turn    :", summary(loc))

# C: the normal cloud (with its starting spread) drives 1 m
loc = StudentLocalizer((-3.2, -2.2, 0.0)); loc.initialize(grid)
print("C before  :", summary(loc))
for _ in range(333): loc._predict(0.003, 0.0)
print("C after   :", summary(loc))

# D: a turn bigger than pi must still be wrapped
loc = tight()
for _ in range(250): loc._predict(0.0, 0.0176)
print("D max |theta|:", round(max(abs(p.theta) for p in loc.particles), 3), "(must be below 3.142)")