"""
CurlingEnv – A headless 2D curling simulation built on Gymnasium + Pymunk.

The agent delivers a single impulse (power & angle) to a stone and is
rewarded by how close the stone ends up to the target ("button").

Designed to be trained with Stable-Baselines3 (PPO or similar).
"""

import math
from typing import Any, Dict, Optional, Tuple

import gymnasium
import numpy as np
import pymunk
from gymnasium import spaces

try:
    import pygame
except ImportError:
    pygame = None  # Pygame is optional; only needed for render_mode="human"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SHEET_WIDTH = 200.0  # Half-width of the playable area (x ∈ [-200, 200])
SHEET_LENGTH = 600.0  # Length of the sheet  (y ∈ [-50, 600])
TARGET_POS = (0.0, 500.0)  # Centre of the "button" (house)

# Out-of-bounds limits (a little margin beyond the sheet edges)
OOB_X = SHEET_WIDTH + 50.0  # |x| > 250 → out of bounds
OOB_Y_MIN = -50.0  # y < -50  → behind the hack
OOB_Y_MAX = SHEET_LENGTH + 50.0  # y > 650  → past the back wall

STONE_RADIUS = 14.5  # Approx. real radius scaled to our coordinate system
STONE_MASS = 19.0  # ~19 kg regulation stone
STONE_START = (0.0, 0.0)  # Starting (release) position

MAX_POWER = 12_000.0  # Maximum impulse magnitude (scaled up to compensate for damping)
ICE_DAMPING = 0.4  # Fraction of velocity retained PER SECOND (pymunk convention).
# 0.4 = lose 60 %/s → stone visibly decelerates and stops in ~5 s.
# (Old value 0.985 was nearly frictionless – only 1.5 % loss/s!)
VELOCITY_THRESHOLD = 0.5  # Stone is "stopped" when speed drops below this
SLOW_SPEED_THRESHOLD = 5.0  # "Crawling" – too slow to ever reach the house
MIN_Y_FOR_SLOW = 100.0  # If still below this Y and crawling → give up early

PHYSICS_DT = 1.0 / 60.0  # Pymunk timestep (60 Hz)
MAX_PHYSICS_STEPS = 10_000  # Safety cap so the sim can't loop forever

# Pygame rendering constants
SCREEN_WIDTH = 400
SCREEN_HEIGHT = 700
# House ring radii (in physics units – scaled to pixels by the coord mapper)
HOUSE_RADII = [60, 40, 20]  # Blue (outer), White (middle), Red (inner)
# Colours (R, G, B)
COLOR_ICE = (220, 235, 245)  # Light blue-white ice
COLOR_HOUSE_BLUE = (0, 0, 200)
COLOR_HOUSE_WHITE = (255, 255, 255)
COLOR_HOUSE_RED = (200, 0, 0)
COLOR_STONE = (230, 200, 0)  # Yellow stone
COLOR_STONE_OUTLINE = (120, 100, 0)


class CurlingEnv(gymnasium.Env):
    """
    A single-throw curling environment.

    * **Action** ``[power, angle]`` – both in [-1, 1], mapped internally to
      real impulse magnitude and direction.
    * **Observation** – the stone's final ``[x, y]`` position after it stops.
    * **Reward** – negative Euclidean distance to the target (closer → higher).
    * **Episode** – one throw; ``terminated`` is always ``True`` after ``step()``.
    """

    metadata: Dict[str, Any] = {"render_modes": ["human"]}

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(
        self,
        render_mode: Optional[str] = None,
        show_every_n: int = 0,
    ) -> None:
        super().__init__()

        self.render_mode = render_mode

        # --- "Show every N" mode ------------------------------------------
        # When show_every_n > 0 the env stays headless most of the time but
        # opens a Pygame window for every Nth episode so you can watch the
        # AI's progress during training without slowing everything down.
        self.show_every_n = show_every_n
        self.episode_count = 0
        self._rendering_this_episode = False  # flipped on/off each reset

        # --- Pygame setup (only when we want a visible window) ------------
        self.screen = None
        self.clock = None
        if self.render_mode == "human":
            self._ensure_pygame_init()

        # --- Action space: [power, angle] each in [-1, 1] ----------------
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            shape=(2,),
            dtype=np.float32,
        )

        # --- Observation space: stone's [x, y] after it stops -------------
        #     Bounds are generous so observations remain valid even when
        #     the stone overshoots the sheet. Final obs is clipped to these.
        obs_low = np.array([-15_000.0, -15_000.0], dtype=np.float32)
        obs_high = np.array([15_000.0, 15_000.0], dtype=np.float32)
        self.observation_space = spaces.Box(
            low=obs_low,
            high=obs_high,
            shape=(2,),
            dtype=np.float32,
        )

        # Target position (the "button")
        self.target = np.array(TARGET_POS, dtype=np.float32)

        # Pymunk objects (created fresh every reset)
        self.space: Optional[pymunk.Space] = None
        self.stone_body: Optional[pymunk.Body] = None
        self.stone_shape: Optional[pymunk.Circle] = None

    # ------------------------------------------------------------------
    # Lazy Pygame init / teardown
    # ------------------------------------------------------------------
    def _ensure_pygame_init(self) -> None:
        """Create the Pygame window if it doesn't exist yet."""
        if self.screen is not None:
            return
        assert (
            pygame is not None
        ), "pygame is required for rendering. Install it with: pip install pygame"
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("CurlingEnv")
        self.clock = pygame.time.Clock()

    def _ensure_pygame_quit(self) -> None:
        """Destroy the Pygame window if it exists."""
        if self.screen is None:
            return
        pygame.quit()
        self.screen = None
        self.clock = None

    # ------------------------------------------------------------------
    # Coordinate mapping – physics ↔ screen
    # ------------------------------------------------------------------
    def _physics_to_screen(self, px: float, py: float) -> Tuple[int, int]:
        """
        Convert physics coordinates to Pygame screen pixels.

        Physics frame:
            X ∈ [-200, 200]  → screen X ∈ [0, 400]   (centre at 200)
            Y ∈ [  -50, 650] → screen Y ∈ [700, 0]    (flip so +Y is up)

        We map Y so that physics-y = -50 sits at the very bottom of the
        window and physics-y = 650 sits at the very top, giving a visible
        range that comfortably covers the sheet (0-600) with a little
        margin on each end.
        """
        sx = int(px + SCREEN_WIDTH / 2)  # shift so x=0 → centre
        sy = int(SCREEN_HEIGHT - (py + 50))  # flip & shift y
        return sx, sy

    def _physics_radius_to_pixels(self, r: float) -> int:
        """Convert a physics-unit radius to screen pixels (1:1 scale)."""
        return max(int(r), 1)

    # ------------------------------------------------------------------
    # Bounds check
    # ------------------------------------------------------------------
    def _is_out_of_bounds(self) -> bool:
        """Return True if the stone has left the playable area."""
        x, y = self.stone_body.position
        return abs(x) > OOB_X or y < OOB_Y_MIN or y > OOB_Y_MAX

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Clear the world, spawn a fresh stone, return initial observation."""
        super().reset(seed=seed)

        # --- Episode counter & periodic rendering -------------------------
        self.episode_count += 1
        if self.show_every_n > 0:
            if self.episode_count % self.show_every_n == 0:
                # Time to show one!
                self._rendering_this_episode = True
                self._ensure_pygame_init()
            else:
                self._rendering_this_episode = False
        else:
            # Normal mode: render every episode if render_mode is "human"
            self._rendering_this_episode = self.render_mode == "human"

        # --- Create a brand-new Pymunk space (top-down → zero gravity) ----
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)

        # Global damping: each step every body's velocity is multiplied by
        # this factor, making stones gradually decelerate on the "ice".
        self.space.damping = ICE_DAMPING

        # --- Spawn the stone at the start position ------------------------
        self.stone_body = pymunk.Body(
            mass=STONE_MASS,
            moment=pymunk.moment_for_circle(STONE_MASS, 0, STONE_RADIUS),
        )
        self.stone_body.position = STONE_START

        self.stone_shape = pymunk.Circle(self.stone_body, STONE_RADIUS)
        self.stone_shape.elasticity = 0.3
        self.stone_shape.friction = 0.4  # Contact friction (stone-to-wall etc.)

        self.space.add(self.stone_body, self.stone_shape)

        # Initial observation: stone sitting at start
        obs = np.array(
            [self.stone_body.position.x, self.stone_body.position.y], dtype=np.float32
        )
        info: Dict[str, Any] = {}
        return obs, info

    # ------------------------------------------------------------------
    # Step
    # ------------------------------------------------------------------
    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute one throw.

        1. Map ``action`` from [-1, 1] to physical impulse.
        2. Apply impulse to the stone.
        3. Simulate until the stone stops.
        4. Compute reward (negative distance to target).

        Returns the standard Gymnasium 5-tuple.
        """
        assert (
            self.stone_body is not None and self.space is not None
        ), "Call reset() before step()."

        # --- Decode action ------------------------------------------------
        raw_power, raw_angle = float(action[0]), float(action[1])

        # power: map [-1, 1] → [0, MAX_POWER]  (clamp first for safety)
        power = np.clip((raw_power + 1.0) / 2.0, 0.0, 1.0) * MAX_POWER

        # angle: map [-1, 1] → [-π/4, π/4] centred on the positive-y axis
        #         (a real curler throws roughly "forward" with slight aim)
        angle_offset = np.clip(raw_angle, -1.0, 1.0) * (math.pi / 4.0)
        angle = math.pi / 2.0 + angle_offset  # π/2 = straight up (positive y)

        # Decompose into (Fx, Fy) impulse vector
        impulse_x = power * math.cos(angle)
        impulse_y = power * math.sin(angle)

        # --- Apply the impulse at the stone's centre of mass --------------
        self.stone_body.apply_impulse_at_local_point((impulse_x, impulse_y))

        # --- Run physics until the stone comes to rest --------------------
        for _ in range(MAX_PHYSICS_STEPS):
            self.space.step(PHYSICS_DT)
            speed = self.stone_body.velocity.length

            # ---- Live rendering (every physics tick) ---------------------
            if self._rendering_this_episode and self.screen is not None:
                self._render_frame()

            # ---- Out-of-bounds early exit --------------------------------
            if self._is_out_of_bounds():
                self.stone_body.velocity = (0.0, 0.0)
                break

            # ---- Too-slow early exit -------------------------------------
            # If the stone is crawling and hasn't even made it past the
            # early part of the sheet, it'll never reach the house.
            if (
                speed < SLOW_SPEED_THRESHOLD
                and self.stone_body.position.y < MIN_Y_FOR_SLOW
            ):
                self.stone_body.velocity = (0.0, 0.0)
                break

            if speed < VELOCITY_THRESHOLD:
                # Zero out residual creep so observation is perfectly stable
                self.stone_body.velocity = (0.0, 0.0)
                break

        # --- Build observation & reward -----------------------------------
        final_pos = np.array(
            [self.stone_body.position.x, self.stone_body.position.y],
            dtype=np.float32,
        )

        # Clip into observation bounds so SB3 never sees out-of-range values
        final_pos = np.clip(
            final_pos,
            self.observation_space.low,
            self.observation_space.high,
        )

        distance = float(np.linalg.norm(final_pos - self.target))
        reward = -distance  # Closer to zero is better

        # One throw = one episode
        terminated = True
        truncated = False

        oob = self._is_out_of_bounds()
        stopped_early = (
            oob
            or final_pos[1] < MIN_Y_FOR_SLOW  # weak throw that never reached the house
        )
        info: Dict[str, Any] = {
            "distance_to_target": distance,
            "final_position": final_pos.tolist(),
            "out_of_bounds": oob,
            "stopped_early": stopped_early,
        }

        # If this was a periodic "show" episode, close the window so the
        # next episodes run headless again (fast).
        if self.show_every_n > 0 and self._rendering_this_episode:
            self._rendering_this_episode = False
            self._ensure_pygame_quit()

        return final_pos, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # Rendering helpers
    # ------------------------------------------------------------------
    def _render_frame(self) -> None:
        """Draw one frame: ice, house rings, stone – then flip the display."""
        assert self.screen is not None and self.clock is not None

        # Pump events so the OS doesn't think the window is unresponsive
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        # 1) Ice background
        self.screen.fill(COLOR_ICE)

        # 2) House – three concentric circles at the target position
        tx, ty = self._physics_to_screen(*TARGET_POS)
        house_colors = [COLOR_HOUSE_BLUE, COLOR_HOUSE_WHITE, COLOR_HOUSE_RED]
        for color, radius in zip(house_colors, HOUSE_RADII):
            pygame.draw.circle(
                self.screen,
                color,
                (tx, ty),
                self._physics_radius_to_pixels(radius),
            )

        # 3) Stone – yellow filled circle with a darker outline
        if self.stone_body is not None:
            sx, sy = self._physics_to_screen(
                self.stone_body.position.x, self.stone_body.position.y
            )
            pixel_r = self._physics_radius_to_pixels(STONE_RADIUS)
            pygame.draw.circle(self.screen, COLOR_STONE, (sx, sy), pixel_r)
            pygame.draw.circle(self.screen, COLOR_STONE_OUTLINE, (sx, sy), pixel_r, 2)

        # 4) Flip & tick
        pygame.display.flip()
        self.clock.tick(60)  # Cap at 60 FPS to match physics rate

    # ------------------------------------------------------------------
    # Gymnasium render / close
    # ------------------------------------------------------------------
    def render(self) -> None:
        """Called by Gymnasium – draws a single frame when mode is 'human'."""
        if self._rendering_this_episode and self.screen is not None:
            self._render_frame()

    def close(self) -> None:
        """Clean up Pymunk + Pygame resources."""
        self.space = None
        self.stone_body = None
        self.stone_shape = None
        self._ensure_pygame_quit()


# ======================================================================
# Quick smoke-test: run a few random episodes to verify the env works.
# ======================================================================
if __name__ == "__main__":
    import time
    from gymnasium.utils.env_checker import check_env

    # --- Sanity-check with a headless instance first ----------------------
    headless_env = CurlingEnv()
    check_env(headless_env.unwrapped, skip_render_check=True)
    headless_env.close()
    print("✓ Environment passed Gymnasium check_env()\n")

    # --- Visual demo with Pygame window -----------------------------------
    env = CurlingEnv(render_mode="human")

    for ep in range(5):
        obs, info = env.reset()
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        print(
            f"Episode {ep + 1}: action={action}, "
            f"final_pos=({obs[0]:+.1f}, {obs[1]:+.1f}), "
            f"distance={info['distance_to_target']:.1f}, "
            f"reward={reward:.1f}"
        )
        # Brief pause so you can see where the stone landed
        time.sleep(0.8)

    env.close()
    print("\nReady for SB3 training!")
