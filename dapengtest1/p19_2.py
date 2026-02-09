import time
from scipy import stats
from d2l import torch as d2l


# 搜索器，各种办法搜索参数空间
class HPOSearcher(d2l.HyperParameters):  #@save
    def sample_configuration(self) -> dict:
        raise NotImplementedError

    def update(self, config: dict, error: float, additional_info=None):
        pass


class RandomSearcher(HPOSearcher):  #@save
    def __init__(self, config_space: dict, initial_config=None):
        # save_hyperparameters() 是 d2l.HyperParameters 类提供的方法，它会自动将构造函数的所有参数保存为同名的实例属性
        # 因此 config_space 参数就变成了 self.config_space 实例变量
        self.save_hyperparameters()

    def sample_configuration(self) -> dict:
        # 第一次是用户输入初始配置，之后每次随机采样
        if self.initial_config is not None:
            result = self.initial_config
            self.initial_config = None
        else:
            result = {
                name: domain.rvs() for name, domain in self.config_space.items()
            }
        return result


# 调度器 我理解是管理资源的和决策训练时间的，如早停等
# 决定何时以及运行多长时间来执行一个试验，调度器还可以决定诸如 max_epochs（即模型训练多久）等参数。
class HPOScheduler(d2l.HyperParameters):  #@save
    def suggest(self) -> dict:
        raise NotImplementedError

    def update(self, config: dict, error: float, info=None):
        raise NotImplementedError


class BasicScheduler(HPOScheduler):  #@save
    def __init__(self, searcher: HPOSearcher):
        self.save_hyperparameters()

    # 开启一个新的超参数配置
    def suggest(self) -> dict:
        return self.searcher.sample_configuration()

    # 根据配置的表现更新
    def update(self, config: dict, error: float, info=None):
        self.searcher.update(config, error, additional_info=info)


# 调优器
class HPOTuner(d2l.HyperParameters):  #@save
    def __init__(self, scheduler: HPOScheduler, objective: callable):
        self.save_hyperparameters()
        # 用于绘图的结果记录
        self.incumbent = None
        self.incumbent_error = None
        self.incumbent_trajectory = []
        self.cumulative_runtime = []
        self.current_runtime = 0
        self.records = []

    def run(self, number_of_trials):
        for i in range(number_of_trials):
            start_time = time.time()
            config = self.scheduler.suggest()
            print(f"Trial {i}: config = {config}")
            # 调用目标函数（objective），传入超参数配置，返回模型性能指标（通常是误差）
            error = self.objective(**config)
            error = float(error.cpu().detach().numpy())
            self.scheduler.update(config, error)
            runtime = time.time() - start_time
            # 调用记录函数，保存试验结果用于后续分析和可视
            self.bookkeeping(config, error, runtime)
            print(f"    error = {error}, runtime = {runtime}")


@d2l.add_to_class(HPOTuner)  #@save
def bookkeeping(self, config: dict, error: float, runtime: float):
    self.records.append({"config": config, "error": error, "runtime": runtime})
    # 检查最后一个超参数配置是否优于当前最优配置（incumbent）
    if self.incumbent is None or self.incumbent_error > error:
        self.incumbent = config
        self.incumbent_error = error
    # 将当前最佳观测性能添加到优化轨迹中
    self.incumbent_trajectory.append(self.incumbent_error)
    # 累积运行时间
    self.current_runtime += runtime
    # 累积运行时间
    self.cumulative_runtime.append(self.current_runtime)


def hpo_objective_lenet(learning_rate, batch_size, max_epochs=10):  #@save
    model = d2l.LeNet(lr=learning_rate, num_classes=10)
    trainer = d2l.HPOTrainer(max_epochs=max_epochs, num_gpus=1)
    data = d2l.FashionMNIST(batch_size=batch_size)
    # data.get_dataloader(True) 获取训练数据的 DataLoader
    # [0]: 从数据批次中提取输入特征（通常是元组中的第一个元素，第二个元素是标签）
    # iter(...) 创建迭代器   ， next(...) 获取第一个批次的数据
    # apply_init 的第一个参数是元祖 (tensor_data, other_param)，第二个参数是初始化方法
    model.apply_init((next(iter(data.get_dataloader(True)))[0],), d2l.init_cnn)
    trainer.fit(model=model, data=data)
    validation_error = trainer.validation_error()
    return validation_error


if __name__ == '__main__':

    config_space = {
        "learning_rate": stats.loguniform(1e-2, 1),
        "batch_size": stats.randint(32, 256),
    }
    initial_config = {
        "learning_rate": 0.1,
        "batch_size": 128,
    }

    searcher = RandomSearcher(config_space, initial_config=initial_config)
    scheduler = BasicScheduler(searcher=searcher)
    tuner = HPOTuner(scheduler=scheduler, objective=hpo_objective_lenet)
    tuner.run(number_of_trials=5)

    board = d2l.ProgressBoard(xlabel="time", ylabel="error")
    for time_stamp, error in zip(
            tuner.cumulative_runtime, tuner.incumbent_trajectory
    ):
        board.draw(time_stamp, error, "random search", every_n=1)

    d2l.plt.show()
