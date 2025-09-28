import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, deque
import random
import matplotlib.patches as patches
import matplotlib.animation as animation
plt.ioff()  

# GridWorld settings (coordinates: (x,y) with (0,0) top-left)
W, H = 10, 10
start = (0, 0)
goal = (9, 9)
# Randomly generate walls based on a percentage of the grid (excluding start and goal)
wall_pct = 0.15  # e.g., 15% of the grid cells are walls
num_cells = W * H
num_walls = int(num_cells * wall_pct)
all_cells = [(x, y) for x in range(W) for y in range(H)
             if (x, y) != start and (x, y) != goal]
walls = set(random.sample(all_cells, num_walls))
# Ensure start and goal are not in walls (extra safety)
walls.discard(start)
walls.discard(goal)

actions = ['U', 'D', 'L', 'R']
action_delta = {'U': (0,-1), 'D': (0,1), 'L': (-1,0), 'R': (1,0)}

def draw_gridworld():
    fig, ax = plt.subplots(figsize=(5,5))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_xticks(range(W+1))
    ax.set_yticks(range(H+1))
    ax.grid(True)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    
    # Walls
    for (x,y) in walls:
        rect = patches.Rectangle((x, y), 1, 1, facecolor='black')
        ax.add_patch(rect)
        ax.text(x+0.5, y+0.5, "W", color='white',
                ha='center', va='center', fontsize=12, weight='bold')
    
    # Start
    ax.add_patch(patches.Rectangle(start, 1, 1, facecolor='orange'))
    ax.text(start[0]+0.5, start[1]+0.5, f"Start\n({start[0]},{start[1]})", color='white',
            ha='center', va='center', fontsize=10, weight='bold')
    
    # Goal
    ax.add_patch(patches.Rectangle(goal, 1, 1, facecolor='green'))
    ax.text(goal[0]+0.5, goal[1]+0.5, f"Goal\n({goal[0]},{goal[1]})", color='white',
            ha='center', va='center', fontsize=10, weight='bold')
    
    # Coordinates for all cells
    for y in range(H):
        for x in range(W):
            if (x,y) == start or (x,y) == goal or (x,y) in walls:
                continue
            ax.text(x+0.5, y+0.5, f"({x},{y})",
                    ha='center', va='center', fontsize=8, color='blue')
    
    plt.title("GridWorld Layout")
    plt.show()

draw_gridworld()

def is_valid(pos):
    x,y = pos
    if x < 0 or x >= W or y < 0 or y >= H: return False
    if pos in walls: return False
    return True

def step(state, action):
    if state == goal:
        return state, 0, True
    dx,dy = action_delta[action]
    new = (state[0]+dx, state[1]+dy)
    if not is_valid(new):
        new = state  # blocked -> stay
    reward = -1  # step cost
    done = False
    if new == goal:
        reward = 10
        done = True
    return new, reward, done

# Epsilon schedule: linear decay from 0.9 at episode 0 to 0.1 at episode 500
def epsilon_for_episode(ep, max_episodes=500, start_e=0.9, end_e=0.1):
    frac = min(1.0, ep / max_episodes)
    return start_e + (end_e - start_e) * frac

# Utilities
def epsilon_greedy_action(Q, state, eps):
    if random.random() < eps:
        return random.choice(actions)
    else:
        vals = [Q[(state,a)] for a in actions]
        max_val = max(vals)
        # tie-breaking
        best = [a for a,v in zip(actions, vals) if v == max_val]
        return random.choice(best)

def greedy_action(Q, state):
    vals = [Q[(state,a)] for a in actions]
    max_val = max(vals)
    best = [a for a,v in zip(actions, vals) if v == max_val]
    return random.choice(best)

# Monte Carlo (First-Visit) control - on-policy with epsilon-greedy and incremental averaging
def run_monte_carlo(max_episodes=500, gamma=0.8):
    Q = defaultdict(float)
    returns_count = defaultdict(int)
    avg_rewards = []
    for ep in range(max_episodes):
        eps = epsilon_for_episode(ep, max_episodes)
        # generate an episode following current policy (epsilon-greedy wrt Q)
        state = start
        episode = []  # list of (state, action, reward)
        for t in range(1000):
            action = epsilon_greedy_action(Q, state, eps)
            next_state, reward, done = step(state, action)
            episode.append((state, action, reward))
            state = next_state
            if done:
                break
            if t >= 100:  # max steps per episode safety
                break

        # compute total reward for plotting
        total_reward = sum(r for (_,_,r) in episode)
        avg_rewards.append(total_reward)

        # first-visit MC returns
        G = 0.0
        visited_state_action = set()
        # iterate backwards
        for i in range(len(episode)-1, -1, -1):
            s,a,r = episode[i]
            G = gamma * G + r
            if (s,a) not in visited_state_action:
                visited_state_action.add((s,a))
                returns_count[(s,a)] += 1
                # incremental mean update
                alpha = 1.0 / returns_count[(s,a)]
                Q[(s,a)] += alpha * (G - Q[(s,a)])
    return Q, avg_rewards

# Q-Learning
def run_q_learning(max_episodes=500, alpha=0.1, gamma=0.8):
    Q = defaultdict(float)
    avg_rewards = []
    for ep in range(max_episodes):
        eps = epsilon_for_episode(ep, max_episodes)
        state = start
        total_reward = 0
        for t in range(1000):
            action = epsilon_greedy_action(Q, state, eps)
            next_state, reward, done = step(state, action)
            total_reward += reward
            # Q-learning update
            next_vals = [Q[(next_state, a)] for a in actions]
            Q[(state, action)] += alpha * (reward + gamma * max(next_vals) - Q[(state, action)])
            state = next_state
            if done: break
            if t >= 100: break
        avg_rewards.append(total_reward)
    return Q, avg_rewards

# Run experiments
np.random.seed(0)
random.seed(0)
MC_Q, mc_rewards = run_monte_carlo(max_episodes=10000, gamma=0.8)
QL_Q, ql_rewards = run_q_learning(max_episodes=10000, alpha=0.1, gamma=0.8)

# Smooth rewards with moving average for clearer plotting
def moving_average(x, w=20):
    if len(x) < w: return np.array(x)
    return np.convolve(x, np.ones(w)/w, mode='valid')

mc_ma = moving_average(mc_rewards, w=10)
ql_ma = moving_average(ql_rewards, w=10)
episodes_ma = np.arange(len(mc_ma))

# Plot average total reward across episodes (moving average)
plt.figure(figsize=(8,4))
plt.plot(episodes_ma, mc_ma)
plt.plot(episodes_ma, ql_ma)
plt.xlabel('episode')
plt.ylabel('total reward (moving avg)')
plt.title('Average total reward across episodes (moving avg)')
plt.legend(['Monte Carlo (on-policy)', 'Q-Learning'])
plt.grid(True)
plt.show()

# Visualize greedy policy paths for both methods on the grid
def show_policy(Q, title):
    grid = [[' ' for _ in range(W)] for __ in range(H)]
    for y in range(H):
        for x in range(W):
            if (x,y) in walls:
                grid[y][x] = '█'
            elif (x,y) == start:
                grid[y][x] = 'S'
            elif (x,y) == goal:
                grid[y][x] = 'G'
            elif not is_valid((x,y)):
                grid[y][x] = '█'
            else:
                act = greedy_action(Q, (x,y))
                grid[y][x] = act

    print(title)
    for y in range(H):
        print(''.join(f'{c:>2}' for c in grid[y]))

show_policy(MC_Q, "Greedy policy from Monte Carlo Q-values:")
print()
show_policy(QL_Q, "Greedy policy from Q-Learning Q-values:")

# Also show the greedy path from start to goal (following greedy action) for each method
def greedy_path(Q, max_steps=50):
    s = start
    path = [s]
    for _ in range(max_steps):
        if s == goal: break
        a = greedy_action(Q, s)
        s_next, _, done = step(s, a)
        if s_next == s:  # stuck
            break
        path.append(s_next)
        s = s_next
        if done: break
    return path

print("\nMonte Carlo greedy path:", greedy_path(MC_Q))
print("Q-Learning greedy path:", greedy_path(QL_Q))

# Plot raw per-episode totals for reference (small inset-like)
plt.figure(figsize=(8,2))
plt.plot(mc_rewards, alpha=0.6)
plt.plot(ql_rewards, alpha=0.6)
plt.xlabel('episode')
plt.ylabel('total reward')
plt.title('Raw total reward per episode')
plt.legend(['MC', 'Q-Learning'])
plt.grid(True)
plt.show()

# Improved visualization: draw grid, walls, start/goal, and greedy policy arrows

def plot_policy(Q, title, ax):
    ax.set_title(title)
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_xticks(range(W+1))
    ax.set_yticks(range(H+1))
    ax.grid(True)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    
    # Draw walls
    for (x,y) in walls:
        rect = patches.Rectangle((x, y), 1, 1, facecolor='black')
        ax.add_patch(rect)
    
    # Start and goal
    ax.add_patch(patches.Rectangle(start, 1, 1, facecolor='orange'))
    ax.text(start[0]+0.5, start[1]+0.5, 'S', color='white',
            ha='center', va='center', fontsize=12, weight='bold')
    
    ax.add_patch(patches.Rectangle(goal, 1, 1, facecolor='green'))
    ax.text(goal[0]+0.5, goal[1]+0.5, 'G', color='white',
            ha='center', va='center', fontsize=12, weight='bold')
    
    # Draw arrows for greedy policy
    for y in range(H):
        for x in range(W):
            if (x,y) in walls or (x,y) == goal:
                continue
            if not is_valid((x,y)): 
                continue
            s = (x,y)
            a = greedy_action(Q, s)
            dx, dy = action_delta[a]
            ax.arrow(x+0.5, y+0.5, dx*0.3, dy*0.3,
                     head_width=0.2, head_length=0.2, fc='blue', ec='blue')
    
    # Grid overlay
    ax.set_xticks(np.arange(0, W, 1))
    ax.set_yticks(np.arange(0, H, 1))

fig, axs = plt.subplots(1,2, figsize=(10,4))

plot_policy(MC_Q, "Monte Carlo Greedy Policy", axs[0])
plot_policy(QL_Q, "Q-Learning Greedy Policy", axs[1])
plt.tight_layout()
plt.show()


# Also visualize both greedy paths side by side on the grid
def plot_path(Q, title, ax):
    path = greedy_path(Q)
    plot_policy(Q, title, ax)
    # draw path line
    if len(path) > 1:
        xs = [s[0]+0.5 for s in path]
        ys = [s[1]+0.5 for s in path]
        ax.plot(xs, ys, color='red', linewidth=2, marker='o')

fig2, axs2 = plt.subplots(1, 2, figsize=(10, 4))
plot_path(MC_Q, "Monte Carlo Greedy Path", axs2[0])
plot_path(QL_Q, "Q-Learning Greedy Path", axs2[1])
plt.tight_layout()
plt.show()

# ----------------------------
# 1. Simulate episodes using FINAL trained Q-policy
# ----------------------------
def simulate_episodes(Q, num_episodes=100, max_steps=50, eps=0.05, goal=goal):
    episode_paths = []
    for _ in range(num_episodes):
        state = start
        path = [state]
        for t in range(max_steps):
            action = epsilon_greedy_action(Q, state, eps)
            next_state, reward, done = step(state, action)
            path.append(next_state)
            state = next_state
            if done:
                break
        # Safety: trim at first goal
        trimmed = []
        for s in path:
            trimmed.append(s)
            if s == goal:
                break
        episode_paths.append(trimmed)
    return episode_paths

# Simulate 100 episodes using your FINAL Q (QL_Q)
ql_episode_paths = simulate_episodes(QL_Q, num_episodes=100, max_steps=50, eps=0.05)

# ----------------------------
# 2. Subsample to ~10 seconds at 30 FPS
# ----------------------------
all_frame_indices = [
    (ep_idx, step_idx)
    for ep_idx, path in enumerate(ql_episode_paths)
    for step_idx in range(len(path))
]

TARGET_DURATION = 10  # seconds
TARGET_FPS = 30
MAX_FRAMES = TARGET_FPS * TARGET_DURATION  # 300

if len(all_frame_indices) > MAX_FRAMES:
    step_size = len(all_frame_indices) // MAX_FRAMES
    frame_indices = all_frame_indices[::step_size][:MAX_FRAMES]
    print(f"⏩ Subsampled {len(all_frame_indices)} → {len(frame_indices)} frames")
else:
    frame_indices = all_frame_indices

total_frames = len(frame_indices)
actual_duration = total_frames / TARGET_FPS
print(f"🎬 Final: {total_frames} frames at {TARGET_FPS} FPS → {actual_duration:.1f} sec")

# ----------------------------
# 3. Fast animation with blitting
# ----------------------------
fig, ax = plt.subplots(figsize=(6, 5))

# Draw static environment using FINAL Q-policy
plot_policy(QL_Q, "", ax)
ax.set_xticks([])
ax.set_yticks([])

# Dynamic elements
path_line, = ax.plot([], [], 'r-', alpha=0.7, linewidth=2.5)
agent_point, = ax.plot([], [], 'ro', markersize=10)

background = None
TOTAL_EPISODES = len(ql_episode_paths)

def init():
    global background
    fig.canvas.draw()
    background = fig.canvas.copy_from_bbox(ax.bbox)
    path_line.set_data([], [])
    agent_point.set_data([], [])
    return path_line, agent_point

def update(frame):
    global background
    ep_idx, step_idx = frame_indices[frame]
    
    fig.canvas.restore_region(background)
    
    path = ql_episode_paths[ep_idx][:step_idx + 1]
    xs = [s[0] + 0.5 for s in path]
    ys = [s[1] + 0.5 for s in path]
    
    path_line.set_data(xs, ys)
    agent_point.set_data([xs[-1]], [ys[-1]])
    
    ax.set_title(f"Q-Learning Policy (Trained: 10k Episodes): Episode {ep_idx + 1}/{TOTAL_EPISODES}", fontsize=11)
    ax.draw_artist(ax.title)
    
    ax.draw_artist(path_line)
    ax.draw_artist(agent_point)
    
    fig.canvas.blit(ax.bbox)
    fig.canvas.flush_events()
    
    return path_line, agent_point, ax.title

ani = animation.FuncAnimation(
    fig, update, frames=total_frames,
    init_func=init, blit=True, repeat=False
)

plt.close(fig)

# ----------------------------
# 4. Save as MP4
# ----------------------------
print("💾 Saving final policy animation...")
ani.save(
    'q_learning_final_policy.mp4',
    writer='ffmpeg',
    fps=TARGET_FPS,
    dpi=150,
    codec='mpeg4',  # ← use this instead of libx264
    extra_args=['-qscale:v', '5']  # quality: 1=best, 10=good, 31=worst
)

print("✅ Done! Video shows behavior of your 10k-episode trained agent.")