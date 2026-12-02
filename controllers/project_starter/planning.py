"""Grid planning interfaces for the CMPE 185 project."""

from __future__ import annotations
import heapq
from math import hypot

NEIGHBORS = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1),
]


def reconstruct_path(came_from: dict, current: tuple[int, int]) -> list[tuple[int, int]]:
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path

def heuristic(current: tuple[int, int], goal: tuple[int, int]) -> float:
    return hypot(current[0] - goal[0], current[1] - goal[1])

def astar(
    occupancy_grid,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> list[tuple[int, int]]:
    """Plan a collision-free grid path.

    STUDENT TODO: implement A* using the pseudocode in
    `docs/astar_pseudocode.md`. Use the inflated map, reject diagonal corner
    cutting, and return an empty list when no path exists.
    """

    if occupancy_grid.occupied(*start) or occupancy_grid.occupied(*goal):
        return []

    open_queue = [(heuristic(start, goal), start)]
    came_from = {}
    g_score = {start: 0}
    closed_set = set()

    while open_queue:
        _, current = heapq.heappop(open_queue)

        if current == goal:
            return reconstruct_path(came_from, current)
        if current in closed_set:
            continue
        closed_set.add(current)

        for d_r, d_c in NEIGHBORS:
            neighbor = (current[0] + d_r, current[1] + d_c)
            if neighbor in closed_set or occupancy_grid.occupied(*neighbor):
                continue

            is_diagonal = abs(d_r) == 1 and abs(d_c) == 1
            if is_diagonal and (
                occupancy_grid.occupied(current[0] + d_r, current[1]) 
                or occupancy_grid.occupied(current[0], current[1] + d_c)):
                continue

            tentative_g_score = g_score[current] + hypot(d_r, d_c)
            if tentative_g_score < g_score.get(neighbor, float('inf')):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g_score
                heapq.heappush(open_queue, (tentative_g_score + heuristic(neighbor, goal), neighbor))
    
    return []


def simplify_world_path(path: list[tuple[float, float]], minimum_spacing: float = 0.15) -> list[tuple[float, float]]:
    """Remove waypoints that are much closer than the controller needs."""
    if not path:
        return []
    simplified = [path[0]]
    for point in path[1:-1]:
        if hypot(point[0] - simplified[-1][0], point[1] - simplified[-1][1]) >= minimum_spacing:
            simplified.append(point)
    if len(path) > 1:
        simplified.append(path[-1])
    return simplified

