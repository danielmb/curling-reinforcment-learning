"""
Load a trained AI and watch it play.

Usage:
    python play.py                     # loads curling_ai_v1.zip (default)
    python play.py curling_ai_v2       # loads a specific model
"""

import sys
from stable_baselines3 import PPO
from curling_env import CurlingEnv

MODEL_PATH = sys.argv[1] if len(sys.argv) > 1 else "curling_ai_v1"

print(f"Loading model from {MODEL_PATH}...")
model = PPO.load(MODEL_PATH)

print("Opening visual window, watch the AI play!\n")
env = CurlingEnv(render_mode="human")

for i in range(20):
    obs, info = env.reset()
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)
    print(
        f"  Throw {i+1:2d}: "
        f"dist={info['distance_to_target']:5.1f}  "
        f"reward={reward:+7.1f}  "
        f"closest={info['player_closest']}  "
        f"scoring={info['scoring_position']}  "
        f"eKO={info['enemies_knocked_out']}  "
        f"inHouse={info['player_in_house']}"
    )

env.close()
print("\nDone!")
