import random
import numpy as np
from d2l import torch as d2l
from matplotlib import pyplot as plt

seed = 0  # Random number generator seed
gamma = 0.95  # Discount factor
num_iters = 256  # Number of iterations
alpha = 0.9  # Learing rate
epsilon = 0.9  # Epsilon in epsilion gready algorithm
random.seed(seed)  # Set the random seed
np.random.seed(seed)

# Now set up the environment
env_info = d2l.make_env('FrozenLake-v1', seed=seed)


def show_Q_function_progress(env_desc, V_all, pi_all):
    """Defined in :numref:`sec_utils`"""
    # This function visualizes how value and policy changes over time.
    # V: [num_iters, num_states]
    # pi: [num_iters, num_states]

    # 使用所有迭代结果而不是抽样子集
    V = V_all[::25]
    pi = pi_all[::25]

    num_iters = V.shape[0]

    # 计算需要的行数，每行显示4个图片
    num_rows = (num_iters -1) // 5 +1 # 向上取整

    # 设置图形大小，高度根据行数调整
    fig, ax = plt.subplots(figsize=(21, 5 * num_rows))

    for k in range(V.shape[0]):
        plt.subplot(num_rows, 5, k + 1)
        plt.imshow(V[k].reshape(4, 4), cmap="bone")
        ax = plt.gca()
        ax.set_xticks(np.arange(0, 5) - .5, minor=True)
        ax.set_yticks(np.arange(0, 5) - .5, minor=True)
        ax.grid(which="minor", color="w", linestyle='-', linewidth=3)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_xticks([])
        ax.set_yticks([])

        # LEFT action: 0, DOWN action: 1
        # RIGHT action: 2, UP action: 3
        action2dxdy = {0: (-.25, 0), 1: (0, .25),
                       2: (0.25, 0), 3: (0, -.25)}  # 修正UP动作的dy方向

        for y in range(4):
            for x in range(4):
                action = pi[k].reshape(4, 4)[y, x]
                dx, dy = action2dxdy[action]

                if env_desc[y, x].decode() == 'H':
                    ax.text(x, y, str(env_desc[y, x].decode()),
                            ha="center", va="center", color="y",
                            size=20, fontweight='bold')

                elif env_desc[y, x].decode() == 'G':
                    ax.text(x, y, str(env_desc[y, x].decode()),
                            ha="center", va="center", color="w",
                            size=20, fontweight='bold')

                else:
                    ax.text(x, y, str(env_desc[y, x].decode()),
                            ha="center", va="center", color="g",
                            size=15, fontweight='bold')

                # No arrow for cells with G and H labels
                if env_desc[y, x].decode() != 'G' and env_desc[y, x].decode() != 'H':
                    ax.arrow(x, y, dx, dy, color='r', head_width=0.2, head_length=0.15)

        ax.set_title("Step = " + str(k + 1), fontsize=12)

    fig.tight_layout(w_pad=0.5, h_pad=1.0)
    plt.show()


def e_greedy(env, Q, s, epsilon):
    if random.random() < epsilon:
        # env.action_space 表示当前环境允许的所有可能动作集合，sample() 方法会从这个动作空间中等概率地随机选择一个有效动作
        return env.action_space.sample()
    else:
        return np.argmax(Q[s, :])

# 接受环境信息、折扣因子、迭代次数、学习率和探索概率作为参数
def q_learning(env_info, gamma, num_iters, alpha, epsilon):
    env_desc = env_info['desc']  # 获取环境描述（二维数组），说明每个网格项的含义
    env = env_info['env']
    # 获取状态数量
    num_states = env_info['num_states']
    # 获取动作数量
    num_actions = env_info['num_actions']
    # 动作价值函数，每个状态每个动作的Q值：初始化 Q 表，用于存储状态-动作值，初始值为 0, (states, actions),即(16,4)，表示16个状态，每个状态4个动作的Q值
    Q = np.zeros((num_states, num_actions))
    # 状态价值函数，每个状态最佳的Q值：初始化 V 表，用于记录每次迭代中各个状态的最大价值，(num_iters + 1, num_states),(257,16)表示每个迭代下每个状态中的最大Q值(4个状态取最大）
    V = np.zeros((num_iters + 1, num_states))
    # 策略函数，每个状态对应的最佳动作。 初始化策略表 pi，用于记录每次迭代中各状态对应的最佳动作
    pi = np.zeros((num_iters + 1, num_states))

    for k in range(1, num_iters + 1):
        # 重置环境并获取初始状态，设置完成标志为 False，每次随机到done的时候，更新一次V与pi，并更新状态
        state, done = env.reset(), False
        while not done:
            # 使用 ε-贪婪策略选择动作 0=左 (Left) ，1=下 (Down)，2=右 (Right) ， 3=上 (Up)
            action = e_greedy(env, Q, state, epsilon)
            # 执行选定的动作并获取下一个状态、奖励和是否完成的标志。
            next_state, reward, done, _ = env.step(action)
            # 计算目标值：当前奖励加上下一状态的最大预期回报
            # 成功情况：智能体到达终点（'G' 格子）→ reward = 1.0 且 done = True
            # 失败情况：智能体掉入冰洞（'H' 格子）→ reward = 0.0 且 done = True
            # 普通步骤：在普通格子移动 → reward = 0.0 且 done = False
            y = reward + gamma * np.max(Q[next_state, :])
            # 更新 Q 值，使用 Q-learning 更新公式，公式就是这样的，Q[s,a] = Q[s,a] + alpha * (y - Q[s,a])，书本上有误。
            Q[state, action] = Q[state, action] + alpha * (y - Q[state, action])
            state = next_state
        # 遍历所有状态以记录价值函数和策略用于可视化
        for s in range(num_states):
            # 记录当前状态下最大的 Q 值作为该状态的价值
            V[k, s] = np.max(Q[s, :])
            # 记录当前状态下最优的动作
            pi[k, s] = np.argmax(Q[s, :])
    d2l.show_Q_function_progress(env_desc, V[:-1], pi[:-1])






q_learning(env_info=env_info, gamma=gamma, num_iters=num_iters, alpha=alpha, epsilon=epsilon)

d2l.plt.show()
