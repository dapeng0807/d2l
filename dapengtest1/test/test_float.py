import numpy as np

a = np.float32(0.7)
b = a - 1e-17
print(f'{a:.20f}')
print(f'{b:.20f}')
# 存在浮点误差的情况
logits_error = np.array([a, b])
probs_error = np.exp(logits_error) / np.sum(np.exp(logits_error))
print(f"误差概率：{probs_error[0]:.20f},{probs_error[1]:.20f}")  # 苹果≈0.4999，香蕉≈0.5001 → 选择香蕉


a = np.float32(0.7)
b = a - 1e-15
print(f'{a:.20f}')
print(f'{b:.20f}')
# 存在浮点误差的情况
logits_error = np.array([a, b])
probs_error = np.exp(logits_error) / np.sum(np.exp(logits_error))
print(f"误差概率：{probs_error[0]:.20f},{probs_error[1]:.20f}")  # 苹果≈0.4999，香蕉≈0.5001 → 选择香蕉



a = float(1e20)
b = float(-1e20)
c = float(1.0)

print(f'{a:.20f}')
print(f'{b:.20f}')
print(f'{c:.20f}')
# 按照 (a + b) + c 的顺序计算
result1 = (a + b) + c
print((a + b) + c)  # 输出：1.0

# 按照 a + (b + c) 的顺序计算
result2 = a + (b + c)
print(a + (b + c))  # 输出：0.0