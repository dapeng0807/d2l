x = [1, 2, 3]
y = ['a', 'b', 'c']

for index, pair in enumerate(zip(x, y)):
    print(f'索引 {index}: {pair}')


for pair in zip(x, y):
    print(f'{pair}')