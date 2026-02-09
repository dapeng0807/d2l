import torch
import torch.distributions.multinomial as multinomial
from d2l import torch as d2l

fair_probs = torch.ones([6]) / 6
print(multinomial.Multinomial(10, fair_probs).sample())

counts = multinomial.Multinomial(10, fair_probs).sample((100,))
print(counts)
print(counts.shape)
cum_counts = counts.cumsum(dim=0)
print("-----------------------------")
print(cum_counts)
print("-----------------------------")
print(cum_counts.sum(dim=1))
print("-----------------------------")
print(cum_counts.sum(dim=1, keepdims=True))
print("-----------------------------")
estimates = cum_counts / cum_counts.sum(dim=1, keepdims=True)
print(estimates)
print(estimates.shape)
d2l.set_figsize((6, 4.5))
for i in range(6):
    d2l.plt.plot(estimates[:, i].numpy(),
                 label=("P(die=" + str(i + 1) + ")"))
d2l.plt.axhline(y=0.167, color='black', linestyle='dashed')
d2l.plt.gca().set_xlabel('Groups of experiments')
d2l.plt.gca().set_ylabel('Estimated probability')
d2l.plt.legend()
d2l.plt.show()