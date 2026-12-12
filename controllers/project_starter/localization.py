"""Localization interface and student implementation scaffold."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

from odometry import Pose2D, wrap_angle

import heapq
from math import atan2, cos, exp, hypot, log, pi, sin, sqrt

@dataclass
class Particle:
    x: float
    y: float
    theta: float
    weight: float


class StudentLocalizer:
    """Replace the odometry pass-through with Monte Carlo Localization.

    The runnable baseline returns the odometry pose. The class already defines
    the data flow that the main controller expects, so teams can implement the
    particle-filter stages without rewriting the Webots device code.
    """

    SIGMA_HIT = 0.1
    Z_HIT = 0.85
    Z_RAND = 0.15

    TRANS_NOISE_PER_M = 0.10     # m of position noise per m travelled
    TRANS_NOISE_PER_RAD = 0.02   # m of position noise per rad turned
    ROT_NOISE_PER_RAD = 0.10     # rad of heading noise per rad turned
    ROT_NOISE_PER_M = 0.10       # rad of heading noise per m travelled
    NOISE_FLOOR_M = 0.0005       # tiny constant noise while moving
    NOISE_FLOOR_RAD = 0.001

    BEAM_COUNT = 36            # LiDAR beams used per update
    TEMPER = 0.5               # <1 softens scores because beams are not independent
    LIDAR_X_OFFSET = -0.0095   # m; the LiDAR sits 9.5 mm behind the robot origin
    MEASURE_MIN_DIST = 0.02    # m moved before the next measurement update
    MEASURE_MIN_ROT = 0.05     # rad turned before the next measurement update

    RESAMPLE_FRACTION = 0.5    # resample when N_eff < fraction * N
    JITTER_XY = 0.01           # m of spread added to each copied particle
    JITTER_THETA = 0.01        # rad
    CLUSTER_BIN_M = 0.25       # bin size used to find the densest clump
    CLUSTER_RADIUS_M = 0.50    # average only particles this close to that clump

    RECOVERY_FRACTION = 0.05   # share of lowest-weight particles swapped for random ones on EVERY measurement update
    ALPHA_SLOW = 0.02          # slow average of match quality (long memory)
    ALPHA_FAST = 0.30          # fast average of match quality (short memory)
    RECOVERY_RATIO = 0.75      # inject only if fast/slow falls below this
    QUALITY_BEAM_FRACTION = 1.0  # 1.0 = all beams (original). 0.5 stopped box false alarms but broke kidnap recovery in Webots
    MAX_RANDOM_FRACTION = 0.5  # never replace more than half the cloud with random particles
    CLEARANCE_M = 0.09         # random particles stay at least this far from walls
    JUMP_DISTANCE_M = 0.25     # estimate moved this far in ONE step -> a pose jump
    JUMP_HEADING_RAD = 0.50    # estimate turned this much more than the wheels did

    # ---- camera landmark fusion (extension) -------------------------------
    # A detection says "a <colour> panel is at bearing b (and maybe range r)".
    # Panels of one colour may appear at several map positions, so each
    # observation is scored against the best-matching panel of that colour.
    LM_SIGMA_BEARING = 0.06      # rad; ~3.4 pixels of a 96 px / 1.4 rad camera (focal ~57 px)
    LM_SIGMA_RANGE_REL = 0.15    # range error grows with distance (pixel quantization)
    LM_SIGMA_RANGE_ABS = 0.08    # m
    LM_Z_HIT = 0.85
    LM_Z_RAND = 0.15             # floor so one false detection cannot zero the cloud
    LM_TEMPER = 0.7              # <1: successive frames of one panel are correlated
    LM_MIN_MOTION_M = 0.0        # 0 = update on every processed camera frame. The old 2 cm gate let a
    LM_MIN_ROT = 0.0             # look-alike LiDAR particle take over between camera updates (nominal s4)
    LM_CONSISTENCY_MIN = 0.35    # cloud-average hit probability below this = belief disagrees with camera
    LM_STREAK_NEEDED = 3         # inconsistent camera frames in a row before injecting.  The LiDAR
                                 # match quality (w_avg) is NOT used as a gate: in the logs it stays
                                 # ~0.97 while the cloud is locked on a wrong look-alike spot.
    LM_INJECT_FRACTION = 0.25    # share of lowest-weight particles replaced by landmark-guided ones
    LM_INJECT_TRIES = 25
    LM_MIN_PLACE_RANGE_M = 0.5   # range sampled when the detection has no usable range
    LM_MAX_PLACE_RANGE_M = 3.5
    
    def __init__(self, initial_pose: tuple[float, float, float], 
                 particle_count: int = 300, initial_position_std: float = 0.45, 
                 initial_heading_std: float = 0.5, use_lidar_correction: bool = True,
                 seed: int = 185) -> None:
        self.initial_pose = initial_pose
        self.particle_count = particle_count
        self.seed = seed
        self.random = Random(seed)   # one seed per experiment trial (config "seed")
        self.particles: list[Particle] = []
        self.initial_position_std = initial_position_std
        self.initial_heading_std = initial_heading_std
        
        self.grid = None
        self.distance_field: list[list[float]] = []
        self.log_likelihood_field: list[list[float]] = []

        self.floor_log_likelihood = log(self.Z_RAND)
        self._moved_since_measure = 0.0
        self._turned_since_measure = 0.0
        self.n_eff = float(particle_count)
        self.w_avg = 0.0
        self.measurement_updates = 0

        self.use_lidar_correction = use_lidar_correction
        self.resample_count = 0
        self.spread = float("inf")
        self.cluster_fraction = 0.0

        self.free_cells = []
        self.injection_count = 0
        self.jump_count = 0
        self.pose_jumped = False
        self._last_estimate = None

        # camera landmark fusion; stays disabled until set_landmarks() is called
        self.use_camera = False
        self.landmarks = []
        self.landmarks_by_color = {}
        self.camera_x_offset = 0.0305
        self.landmark_updates = 0
        self.landmark_injection_count = 0
        self.landmark_consistency = 1.0
        self.landmark_last_injection_update = -1
        self._lm_streak = 0
        self._lm_moved = 0.0
        self._lm_turned = 0.0

    def initialize(self, occupancy_grid) -> None:
        """Initialize particles over a region or the free space.

        STUDENT TODO:
        1. Select an initial belief for each required test scenario.
        2. Reject particles that fall in occupied cells.
        3. Give valid particles normalized weights.
        """
        self.particles = []

        self.grid = occupancy_grid
        self._build_distance_field(occupancy_grid)

        x0, y0, theta0 = self.initial_pose
        n = self.particle_count
        self.particles = []
        while len(self.particles) < n:
            x = self.random.gauss(x0, self.initial_position_std)
            y = self.random.gauss(y0, self.initial_position_std)
            if occupancy_grid.world_occupied(x,y):
                continue
            theta = wrap_angle(self.random.gauss(theta0, self.initial_heading_std))
            self.particles.append(Particle(x,y,theta,1.0/n))

    def update(
        self,
        odometry_pose: Pose2D,
        delta_motion: tuple[float, float],
        scan_points_robot: list[tuple[float, float]],
        occupancy_grid,
        landmark_observations=None,
    ) -> Pose2D:
        """Return the current best pose estimate.

        ``landmark_observations`` (optional) is a list of camera detections
        (see landmark_camera.Detection) from THIS step, or None when no frame
        was processed.  It is ignored unless set_landmarks() was called.

        STUDENT TODO:
        - Sample the motion model using `delta_motion`.
        - Evaluate a LiDAR measurement likelihood on the supplied map.
        - Normalize weights and monitor effective sample size.
        - Resample when appropriate.
        - Estimate the pose, treating heading as a circular quantity.
        - Add a recovery mechanism for the kidnapped-robot test.

        The pass-through below keeps the starter project runnable.
        """
        _ = delta_motion, scan_points_robot, occupancy_grid
        distance, rotation = delta_motion
        self._predict(distance, rotation)

        self._moved_since_measure += abs(distance)
        self._turned_since_measure += abs(rotation)

        moved_enough = (self._moved_since_measure >= self.MEASURE_MIN_DIST or self._turned_since_measure >= self.MEASURE_MIN_ROT)
        if moved_enough and scan_points_robot:
            self._moved_since_measure = 0.0
            self._turned_since_measure = 0.0
            self._measure(scan_points_robot)

        if self.use_camera and landmark_observations is not None:
            self._lm_moved += abs(distance)
            self._lm_turned += abs(rotation)
            if landmark_observations and (
                self._lm_moved >= self.LM_MIN_MOTION_M or self._lm_turned >= self.LM_MIN_ROT
            ):
                self._lm_moved = 0.0
                self._lm_turned = 0.0
                self._measure_landmarks(landmark_observations)

        estimate = self._estimate()
        self._check_for_pose_jump(estimate, rotation)
        if self.use_lidar_correction:
            return estimate
        return Pose2D(odometry_pose.x, odometry_pose.y, odometry_pose.theta)

    def _build_distance_field(self, grid):
        height, width, res = grid.height, grid.width, grid.resolution

        ## Initialize dist[row][col] as very high distance from walls then update wall cells to 0 distance
        dist = [[1e9] * width for _ in range(height)]
        queue = []
        for row in range(height):
            for col in range(width):
                if grid.cells[row][col] >= grid.occupied_value:
                    dist[row][col] = 0.0
                    queue.append((0.0, row, col))
        heapq.heapify(queue)

        ## (row change, col change, step length in cells)
        moves = [(-1, 0, 1.0), (1,0,1.0), (0,-1,1.0), (0,1,1.0),
                 (-1,-1,sqrt(2)), (-1,1,sqrt(2)), (1,-1,sqrt(2)), (1,1,sqrt(2))]

        while queue:
            d, row, col = heapq.heappop(queue)
            if d > dist[row][col]:
                continue  # We need to keep the smallest entry so discard greater distances
            for d_row, d_col, step in moves:
                n_row, n_col = row + d_row, col + d_col
                if not grid.in_bounds(n_row, n_col):
                    continue
                new_d = d + step * res # Calculate distance of the neighbouring cell
                if new_d < dist[n_row][n_col]: # If the new distance is least distance seen then update it
                    dist[n_row][n_col] = new_d
                    heapq.heappush(queue, (new_d, n_row, n_col))  
        self.distance_field = dist
        self.log_likelihood_field = [
            [log(self.Z_HIT * exp(-0.5 * (d/self.SIGMA_HIT) ** 2) + self.Z_RAND) 
            for d in row] 
            for row in dist]

        self.free_cells = [
            (r, c) for r in range(height) for c in range(width)
            if grid.cells[r][c] < grid.occupied_value and dist[r][c] >= self.CLEARANCE_M
        ]

    def _predict(self, distance: float, rotation: float) -> None:
        moving = distance != 0.0 or rotation != 0.0
        trans_std = (self.TRANS_NOISE_PER_M * abs(distance)
                 + self.TRANS_NOISE_PER_RAD * abs(rotation)
                 + (self.NOISE_FLOOR_M if moving else 0.0))
        rot_std = (self.ROT_NOISE_PER_RAD * abs(rotation)
                + self.ROT_NOISE_PER_M * abs(distance)
                + (self.NOISE_FLOOR_RAD if moving else 0.0))

        for p in self.particles:
            noisy_distance = distance + self.random.gauss(0.0, trans_std)
            noisy_rotation = rotation + self.random.gauss(0.0, rot_std)
            midpoint = p.theta + 0.5 * noisy_rotation
            p.x += noisy_distance * cos(midpoint)
            p.y += noisy_distance * sin(midpoint)
            p.theta = wrap_angle(p.theta + noisy_rotation)

    def _select_beams(self, scan):
        n = len(scan)
        if n > self.BEAM_COUNT:
            step = n/self.BEAM_COUNT
            scan = [scan[int(i * step)] for i in range(self.BEAM_COUNT)]
        return [(fx + self.LIDAR_X_OFFSET, fy) for fx, fy in scan]

    def _beam_log_likelihoods(self, x, y, theta, beams):
        """Log-likelihood of each beam on its own (the score is their sum)."""
        c, s = cos(theta), sin(theta)
        values = []
        for bx, by in beams:
            wx = x + bx * c - by * s # robot frame to world frame
            wy = y + bx * s + by * c
            row, col = self.grid.world_to_cell(wx, wy)
            if self.grid.in_bounds(row, col):
                values.append(self.log_likelihood_field[row][col])
            else:
                values.append(self.floor_log_likelihood)
        return values

    def _log_likelihood(self, x,y,theta, beams):
        return sum(self._beam_log_likelihoods(x, y, theta, beams))

    def _measure(self, scan):
        beams = self._select_beams(scan)
        if not beams: 
            return
        self._inject_random_particles()
        log_likelihoods = [self._log_likelihood(p.x, p.y, p.theta, beams) for p in self.particles]
        per_beam = [self._beam_log_likelihoods(p.x, p.y, p.theta, beams) for p in self.particles]
        log_likelihoods = [sum(values) for values in per_beam]

        # Match quality for kidnap detection: average only each particle's best-matching
        # beams. An unmapped obstacle (the blocker) spoils the beams that hit it, but the
        # rest still match the walls, so the quality stays high. After a kidnap, even the
        # best beams match poorly, so the quality still collapses and recovery fires.
        keep = max(1, int(self.QUALITY_BEAM_FRACTION * len(beams)))
        self.w_avg = sum(
            exp(sum(sorted(values)[-keep:]) / keep) for values in per_beam
        ) / len(per_beam)

        best = max(log_likelihoods)
        new_weights = [p.weight * exp(self.TEMPER * (ll - best)) for p, ll in zip(self.particles, log_likelihoods)]
        total = sum(new_weights)

        if total <= 0.0:
            new_weights = [1.0] * len(self.particles)
            total = float(len(self.particles))
        for p, w in zip(self.particles, new_weights):
            p.weight = w/total
        self.n_eff = 1.0 / sum(p.weight ** 2 for p in self.particles)
        self.measurement_updates += 1
        if self.n_eff < self.RESAMPLE_FRACTION * len(self.particles):
            self._resample()

    def _resample(self):
        """Low-variance resampling with a little jitter on each copied particle."""
        particles = self.particles
        n = len(particles)
        step = 1.0/n
        pointer = self.random.random() * step
        cumulative = particles[0].weight
        index = 0
        fresh = []
        for m in range(n):
            target = pointer + m * step
            while target > cumulative and index < n - 1:
                index += 1
                cumulative += particles[index].weight
            src = particles[index]
            fresh.append(Particle(
                src.x + self.random.gauss(0.0, self.JITTER_XY),
                src.y + self.random.gauss(0.0, self.JITTER_XY),
                wrap_angle(src.theta + self.random.gauss(0.0, self.JITTER_THETA)),
                1.0/n
            ))
        self.particles = fresh
        self.n_eff = float(n)
        self.resample_count += 1

    def _inject_random_particles(self):
        """Always-on recovery: swap the worst few particles for random guesses.

        Done on EVERY measurement update, with no certainty test and no
        dependence on resampling.  The replaced particles are the lowest-weight
        ones, so a well-localized cloud loses nothing useful.  After a kidnap,
        one of the guesses eventually lands near the true pose, scores well and
        takes over.
        """
        n = len(self.particles)
        n_random = min(n - 1, max(1, round(self.RECOVERY_FRACTION * n)))
        worst = sorted(range(n), key=lambda i: self.particles[i].weight)[:n_random]
        for i in worst:
            fresh = self._random_particle()
            fresh.weight = 1.0 / n     # average prior weight; the scan decides its fate
            self.particles[i] = fresh
        self.injection_count += n_random

    # ------------------------------------------------------------------
    # Camera landmark fusion
    # ------------------------------------------------------------------
    def set_landmarks(self, landmarks, camera_x_offset: float = 0.0305) -> None:
        """Enable camera fusion with a list of landmark_camera.Landmark."""
        self.landmarks = list(landmarks)
        self.landmarks_by_color = {}
        for lm in self.landmarks:
            self.landmarks_by_color.setdefault(lm.color, []).append(lm)
        self.camera_x_offset = camera_x_offset
        self.use_camera = bool(self.landmarks)

    def _landmark_hit(self, x, y, theta, obs):
        """Score one detection under one pose.

        Returns (log_likelihood, hit) where ``hit`` in [0, 1] is the Gaussian
        agreement with the best-matching panel of the detected colour and the
        log-likelihood adds a uniform floor for outliers.
        """
        cx = x + self.camera_x_offset * cos(theta)
        cy = y + self.camera_x_offset * sin(theta)
        best = 0.0
        for lm in self.landmarks_by_color.get(obs.color, ()):
            dx, dy = lm.x - cx, lm.y - cy
            r = hypot(dx, dy)
            if r < 1e-6:
                continue
            # Only the front face of a panel can be seen.
            if (cx - lm.x) * cos(lm.normal) + (cy - lm.y) * sin(lm.normal) <= 0.0:
                continue
            bearing_error = wrap_angle(obs.bearing - (atan2(dy, dx) - theta))
            z2 = (bearing_error / self.LM_SIGMA_BEARING) ** 2
            if obs.range_m is not None:
                sigma_r = self.LM_SIGMA_RANGE_REL * r + self.LM_SIGMA_RANGE_ABS
                z2 += ((obs.range_m - r) / sigma_r) ** 2
            hit = exp(-0.5 * z2)
            if hit > best:
                best = hit
        return log(self.LM_Z_HIT * best + self.LM_Z_RAND), best

    def _line_clear(self, x0, y0, x1, y1, stop_short: float = 0.12) -> bool:
        """True if the straight segment crosses no occupied cell (panel wall excluded)."""
        dist = hypot(x1 - x0, y1 - y0)
        steps = int((dist - stop_short) / 0.05)
        for k in range(1, steps + 1):
            t = k * 0.05 / dist
            if self.grid.world_occupied(x0 + (x1 - x0) * t, y0 + (y1 - y0) * t):
                return False
        return True

    def _landmark_particle(self, obs, candidates):
        """Sample a pose consistent with seeing ``obs`` (None if no free sample found)."""
        n = self.particle_count
        for _ in range(self.LM_INJECT_TRIES):
            lm = self.random.choice(candidates)
            if obs.range_m is not None:
                r = obs.range_m * (1.0 + self.random.gauss(0.0, self.LM_SIGMA_RANGE_REL)) \
                    + self.random.gauss(0.0, self.LM_SIGMA_RANGE_ABS)
            else:
                r = self.random.uniform(self.LM_MIN_PLACE_RANGE_M, self.LM_MAX_PLACE_RANGE_M)
            r = max(0.3, r)
            # Robot is in front of the panel: direction panel -> camera within +-90 deg of the normal.
            away = lm.normal + self.random.uniform(-0.5 * pi, 0.5 * pi)
            cam_x = lm.x + r * cos(away)
            cam_y = lm.y + r * sin(away)
            bearing = obs.bearing + self.random.gauss(0.0, self.LM_SIGMA_BEARING)
            theta = wrap_angle(away + pi - bearing)
            x = cam_x - self.camera_x_offset * cos(theta)
            y = cam_y - self.camera_x_offset * sin(theta)
            row, col = self.grid.world_to_cell(x, y)
            if not self.grid.in_bounds(row, col):
                continue
            if self.distance_field[row][col] < self.CLEARANCE_M:
                continue
            if not self._line_clear(cam_x, cam_y, lm.x, lm.y):
                continue
            return Particle(x, y, theta, 1.0 / n)
        return None

    def _inject_landmark_particles(self, obs) -> int:
        """Replace the worst particles with ones placed on the ring the detection implies."""
        candidates = self.landmarks_by_color.get(obs.color)
        if not candidates:
            return 0
        n = len(self.particles)
        k = min(n - 1, max(1, round(self.LM_INJECT_FRACTION * n)))
        worst = sorted(range(n), key=lambda i: self.particles[i].weight)[:k]
        placed = 0
        for i in worst:
            fresh = self._landmark_particle(obs, candidates)
            if fresh is not None:
                self.particles[i] = fresh
                placed += 1
        self.landmark_injection_count += placed
        return placed

    def _measure_landmarks(self, observations) -> None:
        obs_list = [o for o in observations if o.color in self.landmarks_by_color]
        if not obs_list:
            return
        particles = self.particles
        self.landmark_updates += 1

        # 1. Does the current belief explain what the camera sees?
        mean_hit = 0.0
        for p in particles:
            hits = [self._landmark_hit(p.x, p.y, p.theta, o)[1] for o in obs_list]
            mean_hit += p.weight * (sum(hits) / len(hits))
        self.landmark_consistency = mean_hit
        if mean_hit < self.LM_CONSISTENCY_MIN:
            self._lm_streak += 1
        else:
            self._lm_streak = 0

        # 2. Sustained disagreement with the camera -> kidnap / global localization /
        #    wrong look-alike lock: seed particles on the ring the best detection implies.
        if self._lm_streak >= self.LM_STREAK_NEEDED:
            seed = max(obs_list, key=lambda o: (o.range_m is not None, getattr(o, "area_px", 0)))
            if self._inject_landmark_particles(seed):
                self.landmark_last_injection_update = self.landmark_updates
            self._lm_streak = 0

        # 3. Weight update (independent of the LiDAR update; both multiply).
        log_w = []
        for p in particles:
            ll = sum(self._landmark_hit(p.x, p.y, p.theta, o)[0] for o in obs_list)
            log_w.append(self.LM_TEMPER * ll)
        best = max(log_w)
        new_weights = [p.weight * exp(lw - best) for p, lw in zip(particles, log_w)]
        total = sum(new_weights)
        if total <= 0.0:
            return
        for p, w in zip(particles, new_weights):
            p.weight = w / total
        self.n_eff = 1.0 / sum(p.weight ** 2 for p in particles)
        if self.n_eff < self.RESAMPLE_FRACTION * len(particles):
            self._resample()

    def _estimate(self):
        """Collapse the cloud into one pose (mean of the densest clump)."""
        particles = self.particles
        if not particles:
            return Pose2D(*self.initial_pose)

        # 1. Drop particle weight into 25 cm square bins; find the densest 3x3 block.
        size = self.CLUSTER_BIN_M
        bins = {}
        for p in particles:
            key = (int(p.x // size), int(p.y // size))
            bins[key] = bins.get(key, 0.0) + p.weight
        best_key, best_mass = None, -1.0
        for (kx, ky) in bins:
            mass = sum(bins.get((kx + dx, ky + dy), 0.0)
                    for dx in (-1, 0, 1) for dy in (-1, 0, 1))
            if mass > best_mass:
                best_key, best_mass = (kx, ky), mass
        seed_x, seed_y = (best_key[0] + 0.5) * size, (best_key[1] + 0.5) * size

        # 2. Keep only particles near that clump.
        chosen = [p for p in particles
                if (p.x - seed_x) ** 2 + (p.y - seed_y) ** 2 <= self.CLUSTER_RADIUS_M ** 2]
        total = sum(p.weight for p in chosen)
        if not chosen or total <= 0.0:
            chosen, total = particles, sum(p.weight for p in particles)

        # 3. Weighted mean position; heading by averaging unit vectors.
        x = sum(p.weight * p.x for p in chosen) / total
        y = sum(p.weight * p.y for p in chosen) / total
        theta = atan2(sum(p.weight * sin(p.theta) for p in chosen),
                    sum(p.weight * cos(p.theta) for p in chosen))

        # Diagnostics: how tight is the clump, and how much of the belief is in it?
        variance = sum(p.weight * ((p.x - x) ** 2 + (p.y - y) ** 2) for p in chosen) / total
        self.spread = sqrt(variance)
        self.cluster_fraction = total / sum(p.weight for p in particles)
        return Pose2D(x, y, theta)

    def _random_particle(self):
        """A particle at a uniformly random free spot with a random heading."""
        row, col = self.random.choice(self.free_cells)
        cx, cy = self.grid.cell_to_world(row, col)
        half = 0.5 * self.grid.resolution
        return Particle(cx + self.random.uniform(-half, half),
                        cy + self.random.uniform(-half, half),
                        self.random.uniform(-pi, pi),
                        1.0 / self.particle_count)

    def _check_for_pose_jump(self, estimate, rotation):
        self.pose_jumped = False
        last = self._last_estimate
        if last is not None:
            moved = hypot(estimate.x - last.x, estimate.y - last.y)
            heading_surprise = abs(wrap_angle(estimate.theta - last.theta - rotation))
            if moved > self.JUMP_DISTANCE_M or heading_surprise > self.JUMP_HEADING_RAD:
                self.jump_count += 1
                self.pose_jumped = True
        self._last_estimate = estimate

    @property
    def converged(self):
        return self.cluster_fraction > 0.8 and self.spread < 0.15