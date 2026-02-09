def my_generator():
    yield 1
    yield 2
    yield 3


# 调用生成器函数，返回一个生成器对象
gen = my_generator()

# 使用 next() 函数获取生成器的下一个值
print(next(gen))
print(next(gen))
print(next(gen))

print("---------------")
def countdown(n):
    while n > 0:
        yield n
        n -= 1


# 调用生成器函数，传入参数 5
gen = countdown(5)
print(next(gen))
print(next(gen))
# 使用 for 循环遍历生成器的值
for num in gen:
    print("==",num)
#print(num)
