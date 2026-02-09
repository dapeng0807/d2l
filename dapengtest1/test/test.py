import numpy as np


def softmax(x):
    """计算softmax函数"""
    # 减去最大值以避免数值溢出，但不影响最终结果的相对大小
    exp_x = np.exp(x - np.max(x))
    return exp_x / np.sum(exp_x)


# 两个非常接近的数值
a = 1.0
b = 1.0 - 1e-15  # 比a小一个极小的量

# 理想情况下的输入：a > b
ideal_input = np.array([a, b])
ideal_probs = softmax(ideal_input)
print("理想情况下的概率分布:")
print(f"第一个元素: {ideal_probs[0]:.15f}")
print(f"第二个元素: {ideal_probs[1]:.15f}")
print(f"第一个元素是否更大: {ideal_probs[0] > ideal_probs[1]}")
print()

# 引入浮点数精度问题：将数值转换为较低精度
# float32的精度有限，无法区分如此接近的a和b
input_float32 = ideal_input.astype(np.float32)
print("转换为float32后的实际值:")
print(f"第一个元素: {input_float32[0]:.15f}")
print(f"第二个元素: {input_float32[1]:.15f}")
print(f"转换后两个值是否相等: {input_float32[0] == input_float32[1]}")
print()

# 使用低精度数值计算softmax
problematic_probs = softmax(input_float32)
print("使用低精度计算的概率分布:")
print(f"第一个元素: {problematic_probs[0]:.15f}")
print(f"第二个元素: {problematic_probs[1]:.15f}")
print(f"第一个元素是否更大: {problematic_probs[0] > problematic_probs[1]}")
