a = float(1e20)
b = float(-1e20)
c = float(1.0)

print(f'{a:.20f}')
print(f'{b:.20f}')
print(f'{c:.20f}')
# 按照 (a + b) + c 的顺序计算
result1 = (a + b) + c
print("result1 =", (a + b) + c)

# 按照 a + (b + c) 的顺序计算
result2 = a + (b + c)
print("result2 =", a + (b + c))
