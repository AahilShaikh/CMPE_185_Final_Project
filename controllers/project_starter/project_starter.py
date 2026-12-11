"""Runnable CMPE 185 starter controller for the autonomous-delivery project.

The baseline reads encoders and LiDAR, integrates odometry, follows a supplied
waypoint route, draws a diagnostic display, and sends estimates to the grading
Supervisor. It does not access Webots ground truth.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from controller import Robot

from coordinate_frames import lidar_point_to_robot_xy
from landmark_camera import CameraModel, LandmarkDetector, load_landmark_map
from localization import StudentLocalizer
from map_layout import resolve_layout
from navigation import SafetyLayer, WaypointFollower, potential_field_force, unicycle_to_wheels
from occupancy_grid import OccupancyGrid
from odometry import DifferentialDriveOdometry, wrap_angle
from visualization import DisplayVisualizer
from planning import astar, nearest_free_cell, refine_grid, simplify_world_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PLANNING_GRID_INTERPOLATION_FACTOR = 2
INFLATION_M = 0.15
WALL_MARGIN_M = 0.15 # lidar points within this margin are assumed to belong to the wall
MARK_RANGE_M = 1.5 # only mark obstacles seen within this range
K_ATT, MIN_ATT, MAX_ATT = 1.0, 0.5, 1.0
K_REP, INFLUENCE_M = 0.001, 0.10 # weaker push: about 2x attraction at 6 cm instead of 9x
LOOKAHEAD_M = 0.30 # temporary target this far ahead in the field direction for the normal follower
TURN_IN_PLACE_ENTER_RAD = 0.8 # field direction this far off the heading -> stop and rotate (corners)
TURN_IN_PLACE_EXIT_RAD = 0.2 # ...until it is within this, then turn while driving
STOP_DISTANCE_M = 0.08 # anything closer than this ahead: rotate only
STUCK_TIME_S = 8.0 # no progress for this long -> replan (a U-turn takes ~6 s)
PROGRESS_M = 0.05 # "progress" = 5 cm closer to the waypoint


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def lidar_points_in_robot_frame(lidar) -> list[tuple[float, float]]:
    """Return LiDAR point-cloud samples as FLU ``(forward, left)`` pairs."""
    converted: list[tuple[float, float]] = []
    for point in lidar.getPointCloud():
        planar_point = lidar_point_to_robot_xy(point.x, point.y, point.z)
        if planar_point is not None:
            converted.append(planar_point)
    return converted

def build_planning_grid(static_fine, inflated_wall_map, pose, scan_points):
    """Build a grid from the static map and LiDAR scan points for path planning.
    Adds lidar points that are not on the static map, then inflates the grid. 
    Points within the inflated wall map are ignored.
    """
    copy = static_fine.inflated(0.0)  
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    for x_forward, y_left in scan_points:
        #discard far lidar points
        if math.hypot(x_forward, y_left) > MARK_RANGE_M:
            continue
        #convert from robot frame to world frame
        x = pose.x + c * x_forward - s * y_left
        y = pose.y + s * x_forward + c * y_left

        # if the point is on or next to a mapped wall, skip it
        if inflated_wall_map.world_occupied(x, y):
            continue 
        row, col = copy.world_to_cell(x, y)
        if copy.in_bounds(row, col):
            copy.cells[row][col] = copy.occupied_value
    return copy.inflated(INFLATION_M)

def steer_along_field(follower, pose, waypoint, route_end, force_x, force_y, turning_in_place):
    """Turn the potential-field force into (linear, angular) speeds.

    Steers continuously toward the force direction instead of stopping to rotate
    on every small change, so the robot slides along the edge of an obstacle's
    push zone rather than turning back and forth. It still stops and rotates for
    large turns such as corners (with hysteresis so it does not flicker).
    """
    if math.hypot(force_x, force_y) > 1e-6:
        field_heading = math.atan2(force_y, force_x)
    else:
        field_heading = math.atan2(waypoint[1] - pose.y, waypoint[0] - pose.x)
    heading_error = wrap_angle(field_heading - pose.theta)
    distance = follower.distance_to(pose, waypoint)
    follower.last_distance = distance
    follower.last_heading_error = heading_error

    if turning_in_place:
        turning_in_place = abs(heading_error) > TURN_IN_PLACE_EXIT_RAD
    else:
        turning_in_place = abs(heading_error) >= TURN_IN_PLACE_ENTER_RAD

    angular_speed = max(
        -follower.maximum_angular_speed,
        min(follower.maximum_angular_speed, follower.gain_heading * heading_error),
    )
    if turning_in_place:
        follower.state = "rotate"
        return 0.0, angular_speed, True

    # Same speed shaping as the follower: slow down when misaligned, and near the END of the
    # route (not near every waypoint: A* waypoints are only ~0.15 m apart, which would
    # keep the robot at minimum speed the whole time).
    follower.state = "drive"
    distance_scale = min(1.0, follower.distance_to(pose, route_end) / follower.slowdown_distance)
    approach_speed = max(follower.minimum_drive_speed, follower.cruise_speed * distance_scale)
    linear_speed = approach_speed * max(0.0, math.cos(heading_error))
    return linear_speed, angular_speed, False


def plan_route(pose, goal, planning_grid):
    start_cell = nearest_free_cell(planning_grid, planning_grid.world_to_cell(pose.x, pose.y))
    if start_cell is None:
        return []
    
    goal_cell = planning_grid.world_to_cell(*goal)
    waypoints = astar(planning_grid, start_cell, goal_cell)
    if not waypoints:
        return []
    
    world_waypoints = [planning_grid.cell_to_world(*cell) for cell in waypoints]
    world_waypoints = simplify_world_path(world_waypoints)[1:]
    if not world_waypoints: 
        return [tuple(goal)]
    world_waypoints[-1] = tuple(goal)
    return world_waypoints

def setup_landmark_camera(robot, config, layout_name, time_step, localizer):
    """Enable the landmark camera and fusion if the world has the camera.

    Returns ``(camera, detector)``; both are ``None`` when camera fusion is off
    or the world has no ``landmark_camera`` device, in which case the controller
    runs exactly as the LiDAR-only baseline.
    """
    cam_cfg = config.get("camera", {})
    if not config["localization"].get("use_camera", False) or not cam_cfg.get("enabled", True):
        print("Camera fusion: off (LiDAR-only localization)")
        return None, None
    camera = robot.getDevice(cam_cfg.get("device_name", "landmark_camera"))
    if camera is None:
        print("Camera fusion: no 'landmark_camera' device in this world -> LiDAR-only localization")
        return None, None
    try:
        lm_map = load_landmark_map(PROJECT_ROOT / config["landmarks_file"], layout_name)
    except (KeyError, FileNotFoundError) as error:
        print(f"Camera fusion: cannot load landmarks for layout '{layout_name}' ({error}) -> LiDAR-only")
        return None, None
    every = max(1, int(cam_cfg["process_every_steps"]))
    camera.enable(time_step * every)
    model = CameraModel(
        camera.getWidth(), camera.getHeight(), camera.getFov(), float(cam_cfg["position_in_robot_m"][0])
    )
    detector = LandmarkDetector(
        model,
        lm_map.hues_deg,
        lm_map.panel_height_m,
        min_saturation=float(cam_cfg["min_saturation"]),
        min_value=float(cam_cfg["min_value"]),
        hue_tolerance_deg=float(cam_cfg["hue_tolerance_deg"]),
        min_blob_pixels=int(cam_cfg["min_blob_pixels"]),
        max_range_m=float(cam_cfg["max_range_m"]),
    )
    localizer.set_landmarks(lm_map.landmarks, camera_x_offset=model.x_offset)
    print(
        f"Camera fusion: on ({len(lm_map.landmarks)} landmarks, {model.width}x{model.height} px, "
        f"fov {model.fov:.2f} rad, every {every} steps)"
    )
    return camera, detector


def main() -> None:
    config = load_json(PROJECT_ROOT / "config" / "project_config.json")
    layout = resolve_layout(config, PROJECT_ROOT)
    print(f"Map layout: {layout.name}")
    waypoints_data = load_json(layout.waypoints_file)
    grid = OccupancyGrid.from_files(layout.metadata_file, layout.grid_file)
    static_fine = refine_grid(grid, PLANNING_GRID_INTERPOLATION_FACTOR) # for better accuracy when planning
    inflated_wall_map = static_fine.inflated(WALL_MARGIN_M)
    planning_grid = static_fine.inflated(INFLATION_M) # override with dynamic obstacles later

    robot = Robot()
    time_step = int(robot.getBasicTimeStep())

    left_motor = robot.getDevice("left wheel motor")
    right_motor = robot.getDevice("right wheel motor")
    left_encoder = robot.getDevice("left wheel sensor")
    right_encoder = robot.getDevice("right wheel sensor")
    lidar = robot.getDevice("lidar")
    display = robot.getDevice("student display")
    emitter = robot.getDevice("emitter")

    left_motor.setPosition(float("inf"))
    right_motor.setPosition(float("inf"))
    left_motor.setVelocity(0.0)
    right_motor.setVelocity(0.0)
    motor_acceleration = float(config["robot"].get("motor_acceleration_rad_s2", -1.0))
    if motor_acceleration > 0.0:
        left_motor.setAcceleration(motor_acceleration)
        right_motor.setAcceleration(motor_acceleration)
    left_encoder.enable(time_step)
    right_encoder.enable(time_step)
    lidar.enable(time_step)
    lidar.enablePointCloud()

    robot_config = config["robot"]
    controller_config = config["controller"]
    initial_pose = tuple(waypoints_data.get("initial_pose", config["coordinate_frame"]["initial_pose"]))
    odometry = DifferentialDriveOdometry(
        robot_config["wheel_radius_m"],
        robot_config["effective_track_width_m"],
        initial_pose,
    )
    loc_cfg = config["localization"]
    localizer = StudentLocalizer(
        initial_pose,
        loc_cfg["particle_count_recommendation"],
        initial_position_std=loc_cfg["initial_position_std_m"],
        initial_heading_std=loc_cfg["initial_heading_std_rad"],
        use_lidar_correction=(loc_cfg["mode"] != "odometry_baseline"),
        seed=int(loc_cfg.get("seed", 185)),
    )
    localizer.initialize(grid)
    camera, detector = setup_landmark_camera(robot, config, layout.name, time_step, localizer)
    camera_every = max(1, int(config.get("camera", {}).get("process_every_steps", 3)))
    last_injections = 0
    follower = WaypointFollower(
        robot_config["cruise_speed_m_s"],
        controller_config["waypoint_slowdown_distance_m"],
        controller_config["minimum_drive_speed_m_s"],
        controller_config["rotate_enter_heading_error_rad"],
        controller_config["rotate_exit_heading_error_rad"],
        controller_config["heading_gain"],
        controller_config["maximum_angular_speed_rad_s"],
    )
    safety = SafetyLayer(
        controller_config["emergency_stop_distance_m"],
        controller_config["emergency_release_distance_m"],
        controller_config["avoidance_distance_m"],
        controller_config["emergency_turn_speed_rad_s"],
        controller_config["emergency_minimum_turn_steps"],
        controller_config["emergency_clear_steps"],
        controller_config["escape_forward_speed_m_s"],
        controller_config["escape_forward_steps"],
        controller_config["maximum_recoveries_per_waypoint"],
    )
    visualizer = DisplayVisualizer(display, grid)

    goals = list(waypoints_data["delivery_goals"])
    goals.append({"name": "HOME", "position": waypoints_data["home"]["position"]})
    use_astar = controller_config.get("planning_mode") == "astar"
    if use_astar:
        route = plan_route(odometry.pose, tuple(goals[0]["position"]), planning_grid)
        if not route:
            print(f"No path to {goals[0]['name']}")
    else:
        route = [tuple(point) for point in waypoints_data["baseline_waypoints"]]

    active_waypoint = 0
    mission_goal_index = 0
    mission_complete = False
    step_count = 0
    best_distance = float("inf")
    last_progress_time = 0.0
    avoid_state = "clear"
    lost = False
    turning_in_place = False

    print("CMPE 185 autonomous indoor delivery starter, release 4.0.0")
    print(
        f"Run settings: planning={controller_config.get('planning_mode')}, "
        f"localization={loc_cfg['mode']}, seed={localizer.seed}, "
        f"initial std={loc_cfg['initial_position_std_m']} m / {loc_cfg['initial_heading_std_rad']} rad"
    )
    print("Baseline: calibrated encoder odometry + speed-shaped waypoint following")
    print(
        "Drive parameters: "
        f"wheel radius={robot_config['wheel_radius_m']:.4f} m, "
        f"effective track={robot_config['effective_track_width_m']:.4f} m"
    )
    print("Frames: Webots ENU world (x-y floor, z up); robot/LiDAR FLU (+x forward, +y left)")
    print("Ground truth is recorded only by the evaluation Supervisor.")

    while robot.step(time_step) != -1:
        step_count += 1
        left_encoder_value = left_encoder.getValue()
        right_encoder_value = right_encoder.getValue()
        odometry_pose, delta_motion = odometry.update(
            left_encoder_value,
            right_encoder_value,
        )
        scan_points = lidar_points_in_robot_frame(lidar)
        observations = None
        if detector is not None and step_count % camera_every == 0:
            observations = detector.detect(camera.getImage())
        estimate = localizer.update(
            odometry_pose, delta_motion, scan_points, grid, landmark_observations=observations
        )
        if localizer.landmark_injection_count != last_injections:
            last_injections = localizer.landmark_injection_count
            print(
                f"t={robot.getTime():.1f}s: camera landmark injection "
                f"(consistency {localizer.landmark_consistency:.2f}, "
                f"{[(o.color, round(o.bearing, 2)) for o in (observations or [])]})"
            )

        lost_now = use_astar and not localizer.converged
        previous_active_waypoint = active_waypoint
        while not lost_now and active_waypoint < len(route) and follower.distance_to(estimate, route[active_waypoint]) <= controller_config["waypoint_tolerance_m"]:
            active_waypoint += 1
        if active_waypoint != previous_active_waypoint:
            safety.reset_for_waypoint()

        if use_astar:
            if route and active_waypoint >= len(route):
                print(f"Reached {goals[mission_goal_index]['name']}")
                mission_goal_index += 1
                route = []
                active_waypoint = 0
                if mission_goal_index < len(goals):
                    next_goal = goals[mission_goal_index]
                    planning_grid = build_planning_grid(static_fine, inflated_wall_map, estimate, scan_points)
                    route = plan_route(estimate, tuple(next_goal["position"]), planning_grid)
                    safety.reset_for_waypoint()

                    if not route:
                        print(f"No path to {next_goal['name']}")

            # Detect if stuck
            now = robot.getTime()
            if lost_now:
                lost = True
                last_progress_time = now # don't call it "stuck" while relocalizing
            elif lost:
                # The filter just reconverged after being lost: replan from the corrected pose.
                lost = False
                if mission_goal_index < len(goals):
                    goal = goals[mission_goal_index]
                    print(f"Relocalized at t={now:.1f}s: replanning to {goal['name']}")
                    planning_grid = build_planning_grid(static_fine, inflated_wall_map, estimate, scan_points)
                    new_route = plan_route(estimate, tuple(goal["position"]), planning_grid)
                    if new_route:
                        route = new_route
                        active_waypoint = 0
                best_distance = float("inf")
                last_progress_time = now
            # New waypoint so reset the record
            if active_waypoint != previous_active_waypoint:
                best_distance = float("inf")
                last_progress_time = now
            if route and active_waypoint < len(route):
                distance = follower.distance_to(estimate, route[active_waypoint])
                if distance < best_distance - PROGRESS_M:
                    best_distance = distance
                    last_progress_time = now
                # progress hasn't been made in a long time
                elif now - last_progress_time > STUCK_TIME_S:
                    goal = goals[mission_goal_index]
                    print(f"Stuck at t={now:.1f}s: replanning to {goal['name']}")
                    planning_grid = build_planning_grid(static_fine, inflated_wall_map, estimate, scan_points)
                    new_route = plan_route(estimate, tuple(goal["position"]), planning_grid)
                    if new_route:
                        route = new_route
                        active_waypoint = 0
                    best_distance = float("inf")
                    last_progress_time = now

        elif mission_goal_index < len(goals):
            current_goal = tuple(goals[mission_goal_index]["position"])
            if follower.distance_to(estimate, current_goal) <= config["evaluation"]["position_goal_tolerance_m"]:
                mission_goal_index += 1

        if active_waypoint >= len(route):
            linear_speed = 0.0
            angular_speed = 0.0
            minimum_front = min((math.hypot(x, y) for x, y in scan_points), default=float("inf"))
            mission_complete = not use_astar or mission_goal_index >= len(goals)
            controller_state = "complete" if mission_complete else "no_path"
            avoid_state  = "inactive"
            safety.turn_direction = 0.0
            follower.last_distance = 0.0
            follower.last_heading_error = 0.0
        else:
            waypoint = route[active_waypoint]
            if use_astar:
                c, s = math.cos(estimate.theta), math.sin(estimate.theta)
                unmapped_points = [
                    (x_forward, y_left) for x_forward, y_left in scan_points
                    if not inflated_wall_map.world_occupied(
                        estimate.x + c * x_forward - s * y_left,
                        estimate.y + s * x_forward + c * y_left,
                    )
                ]
                force_x, force_y = potential_field_force(
                    estimate, waypoint, unmapped_points,
                    K_ATT, MIN_ATT, MAX_ATT, K_REP, INFLUENCE_M,
                    robot_config["body_radius_m"],
                )

                norm = math.hypot(force_x, force_y)
                near_obstacle = any(
                    math.hypot(x, y) - robot_config["body_radius_m"] <= INFLUENCE_M
                    for x, y in unmapped_points
                )
                if near_obstacle:
                    # Inside an obstacle's push zone: steer smoothly along the field.
                    linear_speed, angular_speed, turning_in_place = steer_along_field(
                        follower, estimate, waypoint, route[-1], force_x, force_y, turning_in_place,
                    )
                else:
                    # Nothing to avoid: the normal follower, which rotates in place at
                    # corners so the robot does not cut past wall ends.
                    turning_in_place = False
                    if norm > 1e-6:
                        waypoint = (
                            estimate.x + LOOKAHEAD_M * force_x / norm,
                            estimate.y + LOOKAHEAD_M * force_y / norm,
                        )
                    linear_speed, angular_speed = follower.command(estimate, waypoint)

                front = [
                    math.hypot(x, y) for x, y in scan_points
                    if x > 0.0 and abs(math.atan2(y, x)) < 0.55
                ]
                minimum_front = min(front, default=float("inf"))
                if lost_now:
                    linear_speed, angular_speed = 0.0, 0.6   # spin in place: fresh scans, no driving blind
                    avoid_state = "localizing"
                elif minimum_front < STOP_DISTANCE_M:
                    linear_speed = 0.0
                    avoid_state = "stopped"
                elif norm < 0.2:
                    avoid_state = "trapped"
                else:
                    avoid_state = "clear"

            else: 
                linear_speed, angular_speed = follower.command(estimate, waypoint)
                linear_speed, angular_speed, minimum_front = safety.filter_command(
                    linear_speed,
                    angular_speed,
                    scan_points,
                )
                avoid_state = safety.state
            controller_state = follower.state

        left_speed, right_speed = unicycle_to_wheels(
            linear_speed,
            angular_speed,
            robot_config["wheel_radius_m"],
            robot_config["effective_track_width_m"],
            robot_config["max_wheel_speed_rad_s"],
        )
        left_motor.setVelocity(left_speed)
        right_motor.setVelocity(right_speed)

        if step_count % controller_config["display_update_steps"] == 0:
            visualizer.draw(
                estimate,
                scan_points,
                route,
                goals,
                min(active_waypoint, max(0, len(route) - 1)),
                config["localization"]["mode"],
                controller_state,
                avoid_state,
                particles=localizer.particles,
            )

        if step_count % controller_config["telemetry_period_steps"] == 0:
            telemetry = {
                "time": robot.getTime(),
                "estimate": list(estimate.as_tuple()),
                "active_waypoint": active_waypoint,
                "mission_goal_index": mission_goal_index,
                "minimum_lidar_range": minimum_front if math.isfinite(minimum_front) else None,
                "mission_complete": mission_complete,
                "mode": config["localization"]["mode"],
                "commanded_linear_speed": linear_speed,
                "commanded_angular_speed": angular_speed,
                "left_wheel_speed": left_speed,
                "right_wheel_speed": right_speed,
                "left_encoder_rad": left_encoder_value,
                "right_encoder_rad": right_encoder_value,
                "lidar_point_count": len(scan_points),
                "controller_state": controller_state,
                "safety_state": avoid_state,
                "escape_turn_direction": safety.turn_direction,
                "distance_to_waypoint": follower.last_distance,
                "heading_error_to_waypoint": follower.last_heading_error,
            }
            emitter.send(json.dumps(telemetry).encode("utf-8"))


if __name__ == "__main__":
    main()
