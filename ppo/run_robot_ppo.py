import matplotlib.pyplot as plt
import matplotlib.patches as patches
from stable_baselines3 import PPO
from train_robot_ppo import MovingObstacleEnv

env = MovingObstacleEnv(size=7, max_steps=80)
model = PPO.load("ppo_moving_obstacles_safe.zip")  # if model file is in current directory


obs, _ = env.reset()
done = False
path = [env.agent_pos]
start_pos = env.agent_pos

plt.figure(figsize=(6, 6))
step_count = 0

while not done:
    plt.clf()

    # Draw grid
    for x in range(env.size):
        for y in range(env.size):
            plt.gca().add_patch(
                patches.Rectangle(
                    (y - 0.5, x - 0.5),
                    1, 1, fill=False, edgecolor="gray", lw=0.5
                )
            )

    # Draw start (red)
    plt.gca().add_patch(
        patches.Rectangle((start_pos[1] - 0.5, start_pos[0] - 0.5), 1, 1, color="red")
    )

    # Draw goal (green)
    plt.gca().add_patch(
        patches.Rectangle((env.goal_pos[1] - 0.5, env.goal_pos[0] - 0.5), 1, 1, color="green")
    )

    # Draw obstacles
    for ox, oy in env.obstacles:
        plt.gca().add_patch(patches.Rectangle((oy - 0.5, ox - 0.5), 1, 1, color="black"))

    # Draw path
    if len(path) > 1:
        ys, xs = zip(*path)
        plt.plot(xs, ys, "--", color="blue", alpha=0.6)

    # Draw robot: thick black dot at current position
    plt.plot(env.agent_pos[1], env.agent_pos[0], "o", color="black", markersize=15)

    plt.xlim(-0.5, env.size - 0.5)
    plt.ylim(-0.5, env.size - 0.5)
    plt.gca().set_aspect("equal")
    plt.pause(0.3)

    print(f"Step {step_count}: Robot pos {env.agent_pos}, Goal pos {env.goal_pos}, Done {done}")
    step_count += 1

    # Predict action
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, done, _, _ = env.step(action)
    path.append(env.agent_pos)

# Keep window open after done
plt.show()
print("✅ Finished. Final position:", env.agent_pos)
