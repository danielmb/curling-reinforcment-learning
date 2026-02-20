"""
CurlingEnv – Phase 2: Guards & Takeouts

A headless 2D curling simulation built on Gymnasium + Pymunk.
The agent throws one stone per episode. The sheet is populated with random
enemy stones (red) in/near the house and friendly guard stones (green)
acting as obstacles.

Reward system:
  • Base:    negative distance from player stone to button (closer = better)
  • Bonus:   +100 for each enemy stone knocked OUT of the house
  • Penalty: -100 for each friendly guard knocked OUT of the house
  • Bonus:   +200 if player stone ends up closest-to-button of ALL stones

Designed for Stable-Baselines3 (PPO or similar).
"""

import math
from typing import Any, Dict, List, Optional, Tuple

import gymnasium
import numpy as np
import pymunk
from gymnasium import spaces

try:
    import pygame
except ImportError:
    pygame = None

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SHEET_WIDTH = 200.0
SHEET_LENGTH = 600.0
TARGET_POS = (0.0, 500.0)  # Centre of the button

OOB_X = SHEET_WIDTH + 50.0
OOB_Y_MIN = -50.0
OOB_Y_MAX = SHEET_LENGTH + 50.0

STONE_RADIUS = 14.5
STONE_MASS = 19.0
STONE_START = (0.0, 0.0)

MAX_POWER = 12_000.0
ICE_DAMPING = 0.4  # Pymunk damping fraction of velocity kept per second
VELOCITY_THRESHOLD = 0.5
SLOW_SPEED_THRESHOLD = 5.0
MIN_Y_FOR_SLOW = 100.0

# Curl (curve) physics lateral force applied each tick
# Real curling: the slower the stone, the more it curls.
# We model this as: lateral_force = CURL_STRENGTH * curl * (1 + CURL_SLOW_BOOST / speed)
# but only while speed > CURL_MIN_SPEED, and the boost is capped at CURL_MAX_MULT.
CURL_STRENGTH = 15.0  # Base lateral force multiplier
CURL_SLOW_BOOST = 30.0  # Extra curl when stone is slow (speed in denominator)
CURL_MIN_SPEED = 8.0  # Stop applying curl below this speed so the stone can rest
CURL_MAX_MULT = 6.0  # Cap the (1 + boost/speed) multiplier to prevent runaway

PHYSICS_DT = 1.0 / 60.0
MAX_PHYSICS_STEPS = 10_000

HOUSE_OUTER_RADIUS = 60.0  # Stone "in the house" if centre within this

# Collision types
COL_PLAYER = 1
COL_ENEMY = 2
COL_FRIENDLY = 3

# Reward weights
REWARD_DIST_SCALE = 1.0  # Base: -distance to button
REWARD_CLOSEST_BONUS = 250.0  # BIG bonus: being the closest stone is the #1 goal
REWARD_SCORING_POS = 30.0  # Per enemy that player is closer to button than
REWARD_ENEMY_KNOCKED_BASE = 10.0  # Small flat bonus per enemy knocked out
REWARD_ENEMY_THREAT_SCALE = 1.5  # Bonus scales with how close the enemy WAS to button
# (removing a stone on the button >> removing edge stone)
REWARD_FRIENDLY_KNOCKED = -80.0  # Penalty per friendly guard displaced

# Stone counts per episode
MIN_ENEMIES, MAX_ENEMIES = 2, 3
MIN_FRIENDLY, MAX_FRIENDLY = 1, 2

# Fixed observation slots (pad with 0 when fewer stones are spawned)
MAX_ENEMY_SLOTS = MAX_ENEMIES  # 3
MAX_FRIENDLY_SLOTS = MAX_FRIENDLY  # 2
# player[x,y] + 3×enemy[x,y] + 2×friendly[x,y] = 12
OBS_SIZE = 2 + MAX_ENEMY_SLOTS * 2 + MAX_FRIENDLY_SLOTS * 2

# Pygame
SCREEN_WIDTH = 400
SCREEN_HEIGHT = 700
HOUSE_RADII = [60, 40, 20]

COLOR_ICE = (220, 235, 245)
COLOR_HOUSE_BLUE = (0, 0, 200)
COLOR_HOUSE_WHITE = (255, 255, 255)
COLOR_HOUSE_RED = (200, 0, 0)
COLOR_PLAYER = (230, 200, 0)
COLOR_PLAYER_OUTLINE = (120, 100, 0)
COLOR_ENEMY = (200, 50, 50)
COLOR_ENEMY_OUTLINE = (100, 20, 20)
COLOR_FRIENDLY = (50, 180, 50)
COLOR_FRIENDLY_OUTLINE = (20, 90, 20)


class CurlingEnv(gymnasium.Env):
    """
    Phase 2 curling environment – guards & takeouts.

    Observation (12 floats):
        [player_x, player_y,
         enemy0_x, enemy0_y, enemy1_x, enemy1_y, enemy2_x, enemy2_y,
         guard0_x, guard0_y, guard1_x, guard1_y]
        Observation returned by reset() shows the board BEFORE the throw
        so the agent can see obstacles and plan its shot.

    Action (3 floats): [power, angle, curl] each in [-1, 1].
        curl: -1 = max curve left, 0 = straight, +1 = max curve right.
    """

    metadata: Dict[str, Any] = {"render_modes": ["human"]}

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(
        self,
        render_mode: Optional[str] = None,
        show_every_n: int = 0,
        difficulty: float = 1.0,
    ) -> None:
        super().__init__()

        self.render_mode = render_mode
        self.show_every_n = show_every_n
        self.episode_count = 0
        self._rendering_this_episode = False

        # Difficulty: 0.0 = empty sheet (just aim for the button)
        #             1.0 = full obstacles (2-3 enemies + 1-2 guards)
        # Can be changed mid-training for curriculum learning.
        self.difficulty = difficulty

        # Pygame
        self.screen = None
        self.clock = None
        if self.render_mode == "human":
            self._ensure_pygame_init()

        # Spaces  (power, angle, curl)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)
        self._curl_input = 0.0  # stored so the physics loop can apply it each tick
        obs_limit = 15_000.0
        self.observation_space = spaces.Box(
            low=-obs_limit, high=obs_limit, shape=(OBS_SIZE,), dtype=np.float32
        )

        self.target = np.array(TARGET_POS, dtype=np.float32)

        # Pymunk state (rebuilt every reset)
        self.space: Optional[pymunk.Space] = None
        self.stone_body: Optional[pymunk.Body] = None
        self.stone_shape: Optional[pymunk.Circle] = None
        self.enemy_stones: List[Tuple[pymunk.Body, pymunk.Circle]] = []
        self.friendly_stones: List[Tuple[pymunk.Body, pymunk.Circle]] = []

        # Snapshots for reward calculation
        self._enemy_start_in_house: List[bool] = []
        self._friendly_start_in_house: List[bool] = []

    # ------------------------------------------------------------------
    # Pygame helpers
    # ------------------------------------------------------------------
    def _ensure_pygame_init(self) -> None:
        if self.screen is not None:
            return
        assert pygame is not None, "pip install pygame"
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("CurlingEnv – Phase 2")
        self.clock = pygame.time.Clock()

    def _ensure_pygame_quit(self) -> None:
        if self.screen is None:
            return
        pygame.quit()
        self.screen = None
        self.clock = None

    # ------------------------------------------------------------------
    # Coordinate mapping
    # ------------------------------------------------------------------
    def _physics_to_screen(self, px: float, py: float) -> Tuple[int, int]:
        sx = int(px + SCREEN_WIDTH / 2)
        sy = int(SCREEN_HEIGHT - (py + 50))
        return sx, sy

    def _physics_radius_to_pixels(self, r: float) -> int:
        return max(int(r), 1)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------
    @staticmethod
    def _dist_to_target(pos) -> float:
        return math.hypot(pos[0] - TARGET_POS[0], pos[1] - TARGET_POS[1])

    @staticmethod
    def _in_house(pos) -> bool:
        return CurlingEnv._dist_to_target(pos) <= HOUSE_OUTER_RADIUS

    @staticmethod
    def _is_oob(pos) -> bool:
        return abs(pos[0]) > OOB_X or pos[1] < OOB_Y_MIN or pos[1] > OOB_Y_MAX

    def _all_bodies(self) -> List[pymunk.Body]:
        bodies: List[pymunk.Body] = []
        if self.stone_body is not None:
            bodies.append(self.stone_body)
        bodies.extend(b for b, _ in self.enemy_stones)
        bodies.extend(b for b, _ in self.friendly_stones)
        return bodies

    def _all_stopped(self) -> bool:
        return all(b.velocity.length < VELOCITY_THRESHOLD for b in self._all_bodies())

    def _create_stone(
        self,
        pos: Tuple[float, float],
        col_type: int,
    ) -> Tuple[pymunk.Body, pymunk.Circle]:
        body = pymunk.Body(
            mass=STONE_MASS,
            moment=pymunk.moment_for_circle(STONE_MASS, 0, STONE_RADIUS),
        )
        body.position = pos
        shape = pymunk.Circle(body, STONE_RADIUS)
        shape.elasticity = 0.8
        shape.friction = 0.5
        shape.collision_type = col_type
        self.space.add(body, shape)
        return body, shape

    def _build_observation(self) -> np.ndarray:
        """
        Fixed-size observation vector (OBS_SIZE = 12):
          [player_x, player_y,
           enemy0_x, enemy0_y, ..., enemy2_y,
           guard0_x, guard0_y, guard1_x, guard1_y]
        """
        obs = np.zeros(OBS_SIZE, dtype=np.float32)
        if self.stone_body:
            obs[0] = self.stone_body.position.x
            obs[1] = self.stone_body.position.y
        off = 2
        for i, (b, _) in enumerate(self.enemy_stones[:MAX_ENEMY_SLOTS]):
            obs[off + i * 2] = b.position.x
            obs[off + i * 2 + 1] = b.position.y
        off = 2 + MAX_ENEMY_SLOTS * 2
        for i, (b, _) in enumerate(self.friendly_stones[:MAX_FRIENDLY_SLOTS]):
            obs[off + i * 2] = b.position.x
            obs[off + i * 2 + 1] = b.position.y
        return obs

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        # Periodic rendering
        self.episode_count += 1
        if self.show_every_n > 0:
            self._rendering_this_episode = self.episode_count % self.show_every_n == 0
            if self._rendering_this_episode:
                self._ensure_pygame_init()
        else:
            self._rendering_this_episode = self.render_mode == "human"

        # Fresh space
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)
        self.space.damping = ICE_DAMPING

        self.enemy_stones = []
        self.friendly_stones = []

        # Player stone at start
        self.stone_body, self.stone_shape = self._create_stone(STONE_START, COL_PLAYER)

        # --- Difficulty-based obstacle spawning ---------------------------
        # difficulty 0.0 → no obstacles at all (learn to aim first)
        # difficulty 0.5 → ~50% chance each stone spawns (1-2 enemies, 0-1 guard)
        # difficulty 1.0 → full spawn (2-3 enemies + 1-2 guards)
        rng = self.np_random
        d = max(0.0, min(1.0, self.difficulty))  # clamp to [0, 1]

        # Enemy stones – randomly placed in / near the house
        n_enemies_max = int(rng.integers(MIN_ENEMIES, MAX_ENEMIES + 1))
        n_enemies = sum(1 for _ in range(n_enemies_max) if rng.random() < d)
        for _ in range(n_enemies):
            a = rng.uniform(0, 2 * math.pi)
            r = rng.uniform(0, HOUSE_OUTER_RADIUS + 20)
            ex = TARGET_POS[0] + r * math.cos(a)
            ey = TARGET_POS[1] + r * math.sin(a)
            self.enemy_stones.append(self._create_stone((ex, ey), COL_ENEMY))

        # Friendly guard stones – mid-sheet, partially blocking the path
        n_friendly_max = int(rng.integers(MIN_FRIENDLY, MAX_FRIENDLY + 1))
        n_friendly = sum(1 for _ in range(n_friendly_max) if rng.random() < d)
        for _ in range(n_friendly):
            fx = rng.uniform(-SHEET_WIDTH * 0.5, SHEET_WIDTH * 0.5)
            fy = rng.uniform(250.0, 420.0)
            self.friendly_stones.append(self._create_stone((fx, fy), COL_FRIENDLY))

        # Snapshot: which stones start in the house, and how close?
        self._enemy_start_in_house = [
            self._in_house(b.position) for b, _ in self.enemy_stones
        ]
        self._enemy_start_dists = [
            self._dist_to_target(b.position) for b, _ in self.enemy_stones
        ]
        self._friendly_start_in_house = [
            self._in_house(b.position) for b, _ in self.friendly_stones
        ]

        obs = np.clip(
            self._build_observation(),
            self.observation_space.low,
            self.observation_space.high,
        )
        info: Dict[str, Any] = {
            "n_enemies": n_enemies,
            "n_friendly": n_friendly,
        }
        return obs, info

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def step(
        self,
        action: np.ndarray,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.stone_body is not None and self.space is not None

        # Decode action  [power, angle, curl]
        raw_power, raw_angle = float(action[0]), float(action[1])
        raw_curl = float(action[2]) if len(action) > 2 else 0.0
        self._curl_input = np.clip(raw_curl, -1.0, 1.0)

        power = np.clip((raw_power + 1.0) / 2.0, 0.0, 1.0) * MAX_POWER
        angle_offset = np.clip(raw_angle, -1.0, 1.0) * (math.pi / 4.0)
        angle = math.pi / 2.0 + angle_offset
        self.stone_body.apply_impulse_at_local_point(
            (power * math.cos(angle), power * math.sin(angle))
        )

        # --- Simulate until ALL stones stop -------------------------------
        for tick in range(MAX_PHYSICS_STEPS):
            self.space.step(PHYSICS_DT)

            # ---- Apply curl (lateral force) to player stone --------
            pv = self.stone_body.velocity
            pspeed = pv.length
            if pspeed > CURL_MIN_SPEED and self._curl_input != 0.0:
                # Perpendicular to velocity: rotate 90° (right-hand rule)
                # curl > 0 → curve right, curl < 0 → curve left
                perp_x = pv.y
                perp_y = -pv.x
                perp_len = math.hypot(perp_x, perp_y)
                if perp_len > 0:
                    perp_x /= perp_len
                    perp_y /= perp_len
                    # Curl gets stronger as stone slows, but capped
                    mult = min(1.0 + CURL_SLOW_BOOST / pspeed, CURL_MAX_MULT)
                    magnitude = CURL_STRENGTH * self._curl_input * mult
                    self.stone_body.apply_force_at_world_point(
                        (perp_x * magnitude, perp_y * magnitude),
                        self.stone_body.position,
                    )

            if self._rendering_this_episode and self.screen is not None:
                self._render_frame()

            # Clamp OOB stones (stop them, don't remove – keeps obs stable)
            for body in self._all_bodies():
                if self._is_oob(body.position):
                    body.velocity = (0.0, 0.0)

            if self._all_stopped():
                for body in self._all_bodies():
                    body.velocity = (0.0, 0.0)
                break

            # Weak-throw early exit
            ps = self.stone_body.velocity.length
            if (
                ps < SLOW_SPEED_THRESHOLD
                and self.stone_body.position.y < MIN_Y_FOR_SLOW
                and tick > 60
            ):
                for body in self._all_bodies():
                    body.velocity = (0.0, 0.0)
                break

        # --- Reward -------------------------------------------------------
        player_pos = tuple(self.stone_body.position)
        player_dist = self._dist_to_target(player_pos)

        # 1) Base: closer to button = better
        reward = -player_dist * REWARD_DIST_SCALE

        # 2) Enemy takeouts, reward scales with how threatening the enemy was.
        #    Removing a stone on the button is worth way more than an edge stone.
        enemies_knocked = 0
        for i, (b, _) in enumerate(self.enemy_stones):
            if self._enemy_start_in_house[i] and not self._in_house(b.position):
                enemies_knocked += 1
                # Threat = how close it WAS to the button (max at centre)
                threat = max(0.0, HOUSE_OUTER_RADIUS - self._enemy_start_dists[i])
                reward += REWARD_ENEMY_KNOCKED_BASE + threat * REWARD_ENEMY_THREAT_SCALE

        # 3) Friendly casualties, penalize displacing guards
        friendlies_knocked = 0
        for i, (b, _) in enumerate(self.friendly_stones):
            if self._friendly_start_in_house[i] and not self._in_house(b.position):
                friendlies_knocked += 1
        reward += friendlies_knocked * REWARD_FRIENDLY_KNOCKED

        # 4) Scoring position, bonus for each enemy the player is now
        #    closer to the button than (in real curling, this is how you
        #    score points: count stones closer than opponent's best)
        enemy_dists = [self._dist_to_target(b.position) for b, _ in self.enemy_stones]
        scoring_count = sum(1 for ed in enemy_dists if player_dist < ed)
        reward += scoring_count * REWARD_SCORING_POS

        # 5) Closest-to-button, the #1 strategic goal in curling
        all_dists = [player_dist] + enemy_dists
        player_closest = player_dist <= HOUSE_OUTER_RADIUS and player_dist == min(
            all_dists
        )
        if player_closest:
            reward += REWARD_CLOSEST_BONUS

        # Observation (post-throw positions)
        obs = np.clip(
            self._build_observation(),
            self.observation_space.low,
            self.observation_space.high,
        )

        terminated = True
        truncated = False
        info: Dict[str, Any] = {
            "distance_to_target": player_dist,
            "final_position": list(player_pos),
            "out_of_bounds": self._is_oob(player_pos),
            "enemies_knocked_out": enemies_knocked,
            "friendlies_knocked_out": friendlies_knocked,
            "scoring_position": scoring_count,
            "player_closest": player_closest,
            "player_in_house": player_dist <= HOUSE_OUTER_RADIUS,
        }

        if self.show_every_n > 0 and self._rendering_this_episode:
            self._rendering_this_episode = False
            self._ensure_pygame_quit()

        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------
    def _render_frame(self) -> None:
        assert self.screen is not None and self.clock is not None

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        self.screen.fill(COLOR_ICE)

        # House rings
        tx, ty = self._physics_to_screen(*TARGET_POS)
        for color, radius in zip(
            [COLOR_HOUSE_BLUE, COLOR_HOUSE_WHITE, COLOR_HOUSE_RED], HOUSE_RADII
        ):
            pygame.draw.circle(
                self.screen,
                color,
                (tx, ty),
                self._physics_radius_to_pixels(radius),
            )

        pr = self._physics_radius_to_pixels(STONE_RADIUS)

        # Enemy stones (red)
        for body, _ in self.enemy_stones:
            sx, sy = self._physics_to_screen(body.position.x, body.position.y)
            pygame.draw.circle(self.screen, COLOR_ENEMY, (sx, sy), pr)
            pygame.draw.circle(self.screen, COLOR_ENEMY_OUTLINE, (sx, sy), pr, 2)

        # Friendly guards (green)
        for body, _ in self.friendly_stones:
            sx, sy = self._physics_to_screen(body.position.x, body.position.y)
            pygame.draw.circle(self.screen, COLOR_FRIENDLY, (sx, sy), pr)
            pygame.draw.circle(self.screen, COLOR_FRIENDLY_OUTLINE, (sx, sy), pr, 2)

        # Player stone (yellow, on top)
        if self.stone_body is not None:
            sx, sy = self._physics_to_screen(
                self.stone_body.position.x, self.stone_body.position.y
            )
            pygame.draw.circle(self.screen, COLOR_PLAYER, (sx, sy), pr)
            pygame.draw.circle(self.screen, COLOR_PLAYER_OUTLINE, (sx, sy), pr, 2)
            # Spin indicator: small dot offset left/right to show curl
            if abs(self._curl_input) > 0.05:
                dot_offset = int(self._curl_input * pr * 0.6)
                pygame.draw.circle(
                    self.screen,
                    COLOR_PLAYER_OUTLINE,
                    (sx + dot_offset, sy),
                    max(pr // 4, 2),
                )

        pygame.display.flip()
        self.clock.tick(60)

    def render(self) -> None:
        if self._rendering_this_episode and self.screen is not None:
            self._render_frame()

    def close(self) -> None:
        self.space = None
        self.stone_body = None
        self.stone_shape = None
        self.enemy_stones = []
        self.friendly_stones = []
        self._ensure_pygame_quit()


# ======================================================================
# Smoke test
# ======================================================================
if __name__ == "__main__":
    import time
    from gymnasium.utils.env_checker import check_env

    headless = CurlingEnv()
    check_env(headless.unwrapped, skip_render_check=True)
    headless.close()
    print("✓ Phase 2 environment passed check_env()\n")

    env = CurlingEnv(render_mode="human")
    for ep in range(5):
        obs, info = env.reset()
        print(
            f"\nEpisode {ep+1}: {info['n_enemies']} enemies, "
            f"{info['n_friendly']} guards"
        )
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(
            f"  dist={info['distance_to_target']:.1f}  "
            f"reward={reward:.1f}  "
            f"enemies_knocked={info['enemies_knocked_out']}  "
            f"friendlies_hit={info['friendlies_knocked_out']}  "
            f"closest={info['player_closest']}"
        )
        time.sleep(1.0)

    env.close()
    print("\nPhase 2 ready for training!")
