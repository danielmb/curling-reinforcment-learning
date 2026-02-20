"""
Manual Shot Runner for CurlingEnv

Run this script to manually specify power/angle and watch the stone slide.
Usage:
    python manual_shot.py
"""

import time
from curling_env import CurlingEnv


def main():
    print("=== Manual Curling Shot Runner ===")
    print("Power ranges from 0.0 (weakest) to 1.0 (strongest)")
    print("Angle ranges from -1.0 (left 45°) to 1.0 (right 45°), 0.0 is straight up")
    print("Curl  ranges from -1.0 (curve left) to 1.0 (curve right), 0.0 is straight")
    # Create environment in human render mode
    env = CurlingEnv(render_mode="human")

    try:
        while True:
            # 1. Reset the sheet
            obs, info = env.reset()
            print("\n--- New Shot Ready ---")

            # 2. Get user input
            try:
                p_str = input("Enter Power [0.0 to 1.0] (or 'q' to quit): ").strip()
                if p_str.lower() == "q":
                    break
                user_power = float(p_str)
                # Map 0..1 input to -1..1 action space
                power = (user_power * 2.0) - 1.0

                a_str = input("Enter Angle [-1.0 to 1.0]: ").strip()
                angle = float(a_str)

                c_str = input("Enter Curl  [-1.0 to 1.0] (0 = straight): ").strip()
                curl = float(c_str)
            except ValueError:
                print("Invalid input! Please enter numbers in the shown ranges.")
                continue

            # 3. Take the step
            print(
                f"Throwing with Power={power:.2f}, Angle={angle:.2f}, Curl={curl:.2f} ..."
            )
            action = [power, angle, curl]

            # The environment loop handles the rendering internally now
            obs, reward, terminated, truncated, info = env.step(action)

            # 4. Report results
            print(f"Result:")
            print(f"  Final Position:      ({obs[0]:.1f}, {obs[1]:.1f})")
            print(f"  Distance to button:  {info['distance_to_target']:.1f}")
            print(f"  Reward:              {reward:.1f}")
            print(f"  Out of Bounds:       {info['out_of_bounds']}")
            print(f"  Player in house:     {info['player_in_house']}")
            print(f"  Closest to button:   {info['player_closest']}")
            print(f"  Enemies knocked out: {info['enemies_knocked_out']}")
            print(f"  Friendlies hit:      {info['friendlies_knocked_out']}")

            # Slight pause to admire the stone
            time.sleep(1.0)

    except KeyboardInterrupt:
        print("\nExiting...")
    finally:
        env.close()
        print("Goodbye!")


if __name__ == "__main__":
    main()
