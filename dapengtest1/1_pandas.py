import os

import pandas  #从excel读取数据

if not os.path.exists('../data'):
    os.mkdir(os.path.join('..', 'data'))
data_file=os.path.join('..', 'data', 'house_tiny.csv')
with open(data_file,'w') as f:
    f.write('NumRooms,Alley,Price\n')
    f.write('NA,Pave,Pave,127500\n')
    f.write('2,NA,10600\n')
    f.write('4,NA,17800\n')
    f.write('NA,NA,14000\n')


data = pandas.read_csv(data_file)
print(data)