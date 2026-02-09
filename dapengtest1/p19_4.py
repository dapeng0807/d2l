from collections import defaultdict
import numpy as np
from scipy import stats
from d2l import torch as d2l

d2l.set_figsize()


# 举个例子r_min=2,r_max=54,eta η=3，则有K=log_3(54/2)=3
# 第一轮：n0=3^3=27个配置，每个跑2个epoch
# 第二轮：n1=3^2=9个配置，每个跑6个个epoch
# 第三轮：n2=3^1=3个配置，每个跑18个epoch
# 第四轮：n3=3^0=1个配置，每个跑54个epoch
# 类似比赛一样，27个配置选一个最佳的
class SuccessiveHalvingScheduler(d2l.HPOScheduler):  #@save
    def __init__(self, searcher, eta, r_min, r_max, prefact=1):
        self.save_hyperparameters()
        # η是每次缩小倍数（也是每次epoch放大倍数），K是总共的“阶梯”数
        self.K = int(np.log(r_max / r_min) / np.log(eta))
        # 定义每一轮有多少个epoch
        self.rung_levels = [r_min * eta ** k for k in range(self.K + 1)]
        # 确保最后一个rung是r_max，估计前面无法整除导致
        if r_max not in self.rung_levels:
            # The final rung should be r_max
            self.rung_levels.append(r_max)
            self.K += 1
        # Bookkeeping
        # 每个rung级别的错误会被存储为一个列表。
        self.observed_error_at_rungs = defaultdict(list)
        self.all_observed_error_at_rungs = defaultdict(list)
        # Our processing queue
        self.queue = []


@d2l.add_to_class(SuccessiveHalvingScheduler)  #@save
def suggest(self):
    if len(self.queue) == 0:
        # Start a new round of successive halving
        # Number of configurations for the first rung:
        # 这里的K是总共的“阶梯”数，根据例子，n0=3^3=27
        # k是固定值，后面队列增加不在这里
        n0 = int(self.prefact * self.eta ** self.K)
        # 跑27次
        for _ in range(n0):
            config = self.searcher.sample_configuration()
            config["max_epochs"] = self.r_min  # Set r = r_min
            self.queue.append(config)
    # Return an element from the queue
    return self.queue.pop()


@d2l.add_to_class(SuccessiveHalvingScheduler)  #@save
def update(self, config: dict, error: float, info=None):
    ri = int(config["max_epochs"])  # Rung r_i
    # 更新底层搜索器（如贝叶斯优化）
    self.searcher.update(config, error, additional_info=info)
    # 轮次rung 是key，值是一个包含（配置，误差）元组的列表，第一轮有27个 config
    self.all_observed_error_at_rungs[ri].append((config, error))
    # ri是当前轮次的epoch数，比如2、6、18、54。 上面例子中，max_epochs=2时，ri=2
    if ri < self.r_max:
        # observed_error_at_rungs 存储一个轮次中的（配置，误差）元组列表，每个轮次清空后重新开始
        # 用来再当前轮子中，选择top n
        self.observed_error_at_rungs[ri].append((config, error))
        # self.rung_levels.index(ri) 当前轮次，如第一轮是0，Ki是反过来的值为3
        ki = self.K - self.rung_levels.index(ri)
        # 当前轮次需要观察的配置数量，即当前轮次参赛者个数，3的3次方=27
        ni = int(self.prefact * self.eta ** ki)
        # 一个轮子中，检测参赛者个数是否到达预定值，比如第一轮需要27个配置
        if len(self.observed_error_at_rungs[ri]) >= ni:
            # ki-1 = 2
            kiplus1 = ki - 1
            # 下一轮需要的配置数量，比如第二轮需要9个配置
            niplus1 = int(self.prefact * self.eta ** kiplus1)
            # 下一轮需要9个，所以是从27里面选9个最好的配置
            best_performing_configurations = self.get_top_n_configurations(
                rung_level=ri, n=niplus1
            )
            # 下一轮的epoch数，比如第二轮是6个epoch
            riplus1 = self.rung_levels[self.K - kiplus1]  # r_{i+1}
            # 将下一轮的配置加入队列头部，优先执行
            self.queue = [
                             dict(config, max_epochs=riplus1)
                             for config in best_performing_configurations
                         ] + self.queue
            self.observed_error_at_rungs[ri] = []  # Reset


@d2l.add_to_class(SuccessiveHalvingScheduler)  #@save
def get_top_n_configurations(self, rung_level, n):
    rung = self.observed_error_at_rungs[rung_level]
    if not rung:
        return []
    sorted_rung = sorted(rung, key=lambda x: x[1])
    # 只取配置，不要误差值
    return [x[0] for x in sorted_rung[:n]]


min_number_of_epochs = 2
max_number_of_epochs = 10
eta = 2
num_gpus = 1

config_space = {
    "learning_rate": stats.loguniform(1e-2, 1),
    "batch_size": stats.randint(32, 256),
}
initial_config = {
    "learning_rate": 0.1,
    "batch_size": 128,
}

searcher = d2l.RandomSearcher(config_space, initial_config=initial_config)
scheduler = SuccessiveHalvingScheduler(
    searcher=searcher,
    eta=eta,
    r_min=min_number_of_epochs,
    r_max=max_number_of_epochs,
)
tuner = d2l.HPOTuner(
    scheduler=scheduler,
    objective=d2l.hpo_objective_lenet,
)
tuner.run(number_of_trials=30)


for rung_index, rung in scheduler.all_observed_error_at_rungs.items():
    errors = [xi[1] for xi in rung]
    d2l.plt.scatter([rung_index] * len(errors), errors)
d2l.plt.xlim(min_number_of_epochs - 0.5, max_number_of_epochs + 0.5)
d2l.plt.xticks(
    np.arange(min_number_of_epochs, max_number_of_epochs + 1),
    np.arange(min_number_of_epochs, max_number_of_epochs + 1)
)
d2l.plt.ylabel("validation error")
d2l.plt.xlabel("epochs")

d2l.plt.show()