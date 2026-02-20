from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from curling_env import CurlingEnv


class CurriculumCallback(BaseCallback):
    """
    Curriculum learning callback.

    Tracks average reward over a window of episodes. When the AI
    consistently performs well (avg reward above a threshold), difficulty
    is increased. Prints progress every `log_every` episodes.

    Difficulty stages:
        0.0 → empty sheet (just learn to aim)
        0.3 → occasional obstacles
        0.6 → most stones present
        1.0 → full obstacle course
    """

    def __init__(
        self,
        env: CurlingEnv,
        log_every: int = 1000,
        promote_threshold: float = -50.0,  # avg reward to advance
        promote_window: int = 2000,  # episodes to average over
    ):
        super().__init__()
        self.env = env
        self.log_every = log_every
        self.promote_threshold = promote_threshold
        self.promote_window = promote_window

        # Difficulty stages to progress through
        self.stages = [0.0, 0.3, 0.6, 1.0]
        self.current_stage = 0
        self.env.difficulty = self.stages[0]

        self.ep_count = 0
        self.reward_sum = 0.0
        self.window_rewards: list = []  # rolling window

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" not in info:
                continue
            ep_reward = info["episode"]["r"]
            self.ep_count += 1
            self.reward_sum += ep_reward
            self.window_rewards.append(ep_reward)

            # Keep window at fixed size
            if len(self.window_rewards) > self.promote_window:
                self.window_rewards.pop(0)

            # --- Log every N episodes ---
            if self.ep_count % self.log_every == 0:
                avg = self.reward_sum / self.log_every
                window_avg = (
                    sum(self.window_rewards) / len(self.window_rewards)
                    if self.window_rewards
                    else 0.0
                )
                stage = self.stages[self.current_stage]
                print(
                    f"  [Ep {self.ep_count:>7,d}]  "
                    f"avg(last {self.log_every})={avg:+7.1f}  "
                    f"window={window_avg:+7.1f}  "
                    f"difficulty={stage:.1f}"
                )
                self.reward_sum = 0.0

            # --- Check for promotion ---
            if (
                len(self.window_rewards) >= self.promote_window
                and self.current_stage < len(self.stages) - 1
            ):
                window_avg = sum(self.window_rewards) / len(self.window_rewards)
                if window_avg >= self.promote_threshold:
                    self.current_stage += 1
                    new_diff = self.stages[self.current_stage]
                    self.env.difficulty = new_diff
                    self.window_rewards.clear()  # reset window for new stage
                    print(
                        f"\n  *** DIFFICULTY UP! → {new_diff:.1f} ***"
                        f"  (avg reward was {window_avg:+.1f})\n"
                    )
        return True


# ---- 1. Train with curriculum --------------------------------------------
SHOW_EVERY = 10_000
print(f"Loading environment (visual preview every {SHOW_EVERY:,} episodes)...")
env = CurlingEnv(render_mode=None, show_every_n=SHOW_EVERY, difficulty=0.0)

print("Spawning AI Brain...")
model = PPO(
    "MlpPolicy",
    env,
    verbose=0,
    n_steps=1024,
    batch_size=64,
)

TOTAL_TIMESTEPS = 1_000_000

print(f"\nCurriculum training: {TOTAL_TIMESTEPS:,} throws")
print("  Stage 0: Empty sheet       (learn to aim)")
print("  Stage 1: Light obstacles    (difficulty 0.3)")
print("  Stage 2: Medium obstacles   (difficulty 0.6)")
print("  Stage 3: Full obstacle course (difficulty 1.0)")
print(f"  Promote when avg reward > -50 over 2000 episodes")
print()

callback = CurriculumCallback(
    env=env,
    log_every=1000,
    promote_threshold=-50.0,
    promote_window=2000,
)

model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callback)

model.save("curling_ai_v1")
print(f"\nBrain saved to curling_ai_v1.zip! (final difficulty: {env.difficulty:.1f})")
env.close()

# ---- 2. Watch it play (full difficulty) ----------------------------------
print("\nOpening visual window to watch the AI play (full difficulty)...")
vis_env = CurlingEnv(render_mode="human", difficulty=1.0)
obs, info = vis_env.reset()

for i in range(10):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = vis_env.step(action)
    print(
        f"  Throw {i+1}: dist={info['distance_to_target']:.1f}  "
        f"reward={reward:+.1f}  "
        f"enemies_knocked={info['enemies_knocked_out']}  "
        f"closest={info['player_closest']}"
    )
    if terminated or truncated:
        obs, info = vis_env.reset()

vis_env.close()
print("Done!")
