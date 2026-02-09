import random
import numpy as np
from d2l import torch as d2l


seed = 0  # Random number generator seed
gamma = 0.99  # Discount factor
num_iters = 10  # Number of iterations
random.seed(seed)  # Set the random seed to ensure results can be reproduced
np.random.seed(seed)


# Now set up the environment
env_info = d2l.make_env('FrozenLake-v1', seed=seed)



# 这个是递归，也就是从后（最接近结果的地方，类似迷宫的出口）往前不断计算的过程（找到出发点，类似迷宫从入口如何选择的问题），程序跑出来的图救明白了。
def value_iteration(env_info, gamma, num_iters):
    env_desc = env_info['desc']  # 2D array shows what each item means
    prob_idx = env_info['trans_prob_idx']
    nextstate_idx = env_info['nextstate_idx']
    reward_idx = env_info['reward_idx']
    num_states = env_info['num_states']
    num_actions = env_info['num_actions']
    # mdp(s,a): [(p1,nexts1,r1,d1),(p2,nexts2,r2,d2),..]
    # mdp是一个map，key是16个状态*4个动作(s,a)，value是一个list，
    # 这里状态转移是100%，所以list里面只有一个值，每个元素是4个值，分别是概率，转移状态，奖励，是否结束。
    # 如(0, 0): [(1.0, 0, 0.0, False)] 表示在状态0下，采取动作0后，有100%的概率转移到状态0，奖励0，未结束
    mdp = env_info['mdp']
    # 每个迭代的状态集合，返回值函数（平均回报）(11,16
    V = np.zeros((num_iters + 1, num_states))
    # 每个迭代的状态-动作集合(11,16,4)
    Q = np.zeros((num_iters + 1, num_states, num_actions))
    # 每个迭代的策略集合(11,16)
    pi = np.zeros((num_iters + 1, num_states))

    for k in range(1, num_iters + 1):
        # 16个状态，初始值如下
        # [[b'S' b'F' b'F' b'F'],
        # [b'F' b'H' b'F' b'H'],
        # [b'F' b'F' b'F' b'H'],
        # [b'H' b'F' b'F' b'G']]
        for s in range(num_states):
            # 4个动作(上，下，左，右)
            for a in range(num_actions):
                # s状态下，采取动作a后。所有可能转移的状态集合，在这里每个动作确定后，状态转移是100%的。所以只会有一个，
                # pxrds是4个值：概率，转移状态，奖励，是否结束。
                for pxrds in mdp[(s, a)]:
                    # mdp(s,a): [(p1,next1,r1,d1),(p2,next2,r2,d2),..]，正常情况是list
                    # 获取转移到S1的概率，奖励
                    pr = pxrds[prob_idx]  # p(s'\mid s,a)
                    nextstate = pxrds[nextstate_idx]  # Next state
                    reward = pxrds[reward_idx]  # Reward
                    # 拿上一个迭代的k-1的状态值函数V 计算当前的q值函数
                    Q[k, s, a] += pr * (reward + gamma * V[k - 1, nextstate])
                    # 拿这个替代上面的也是可以的，就不需要V，pi了
                    # Q[k, s, a] += pr * (reward + gamma * np.max(Q[k - 1, nextstate, :]))
            # Record max value and max action
            # 选择最大的q值作为当前的v值函数,表示当前k迭代下，状态s的最大回报
            V[k, s] = np.max(Q[k, s, :])
            # 表示当前k迭代下，状态s下，最佳的策略。
            pi[k, s] = np.argmax(Q[k, s, :])
    d2l.show_value_function_progress(env_desc, V[:-1], pi[:-1])


value_iteration(env_info=env_info, gamma=gamma, num_iters=num_iters)
d2l.plt.show()
# 这个图展示的就是pi再每次迭代下的变化过程，最终收敛到最优策略。