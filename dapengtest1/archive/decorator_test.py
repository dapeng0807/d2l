

def decorator1(func):
    def wrapper(*args, **kwargs):
        print("decorator1开始")
        result = func(*args, **kwargs)
        print("decorator1结束")
        return result
    return wrapper
def decorator2(func):
    def wrapper(*args, **kwargs):
        print("decorator2开始")
        result = func(*args, **kwargs)
        print("decorator2结束")
        return result
    return wrapper


@decorator1
@decorator2
def my_function():
    print("函数主体")



my_function()