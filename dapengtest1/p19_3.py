import logging
from d2l import torch as d2l
from matplotlib.text import Text

logging.basicConfig(level=logging.INFO)
from syne_tune import StoppingCriterion, Tuner
from syne_tune.backend import PythonBackend
from syne_tune.config_space import loguniform, randint
from syne_tune.experiments import load_experiment
from syne_tune.optimizer.baselines import RandomSearch

print(PythonBackend)


# 定义超参数优化目标函数，采用syne_tune框架
def hpo_objective_lenet_syne_tune(learning_rate, batch_size, max_epochs):
    from syne_tune import Reporter
    from d2l import torch as d2l
    import torch.nn as nn

    # model = d2l.LeNet(1,learning_rate, num_classes=10)
    model = d2l.LeNet(learning_rate, num_classes=10)
    trainer = d2l.HPOTrainer(max_epochs, num_gpus=1)
    data = d2l.FashionMNIST(batch_size=batch_size)

    # 使用标准的 PyTorch 权重初始化方式
    def init_weights(m):
        if type(m) == nn.Linear or type(m) == nn.Conv2d:
            nn.init.xavier_uniform_(m.weight)

    model.apply(init_weights)
    # model.apply()
    report = Reporter()
    for epoch in range(1, max_epochs + 1):
        trainer.fit(model=model, data=data)
        validation_error = trainer.validation_error().cpu().detach().numpy()
        report(epoch=epoch, validation_error=float(validation_error))


n_workers = 2  # 需要 <= 可用 GPU 数量
max_wallclock_time = 12 * 60  # 12 分钟
metric = ["validation_error"]
config_space = {
    "learning_rate": loguniform(1e-4, 1),
    "batch_size": randint(32, 256),
    "max_epochs": 4,
}

initial_config = {
    "learning_rate": 0.1,
    "batch_size": 128,
}

#一个基于纯 Python 函数的后端实现，适用于在单机环境中运行试验
# 这是 syne-tune 框架中的一个后端组件，负责执行具体的超参数试验
# 输入参数空间和目标函数
trial_backend = PythonBackend(
    tune_function=hpo_objective_lenet_syne_tune,
    config_space=config_space,
)
# 随机搜索调度器
scheduler = RandomSearch(
    config_space,
    metrics=metric,
    do_minimize=True,
    points_to_evaluate=[initial_config],
)

# HPO整体运行时间停止条件
stop_criterion = StoppingCriterion(max_wallclock_time=max_wallclock_time)

tuner = Tuner(
    trial_backend=trial_backend,
    scheduler=scheduler,
    stop_criterion=stop_criterion,
    n_workers=n_workers,
    print_update_interval=max_wallclock_time * 0.6,
)

tuner.run()

d2l.set_figsize()
tuning_experiment = load_experiment(tuner.name)
tuning_experiment.plot()

d2l.set_figsize([6, 2.5])
results = tuning_experiment.results

for trial_id in results.trial_id.unique():
    df = results[results["trial_id"] == trial_id]
    d2l.plt.plot(
        df["st_tuner_time"],
        df["validation_error"],
        marker="o"
    )

d2l.plt.xlabel("wall-clock time")
d2l.plt.ylabel("objective function")
Text(0, 0.5, 'objective function')


d2l.plt.show()