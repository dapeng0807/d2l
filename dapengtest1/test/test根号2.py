
#值迭代算法 求平方根。压缩映射算法
def test(x):
    return (x+169/x)/2


def yasuoyinshe(x):
    print(x)
    for i in range(100):
        x=test(x)
        print(x)


yasuoyinshe(10000000)


