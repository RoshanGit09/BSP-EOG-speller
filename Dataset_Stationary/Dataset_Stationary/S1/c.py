from scipy.io import loadmat

# Load the .mat file
data = loadmat('D:\\COLLEGE\\Sem-5\\BSP\\Dataset_Stationary\\Dataset_Stationary\\S1\\ControlSignal.mat')

# View all variable names
print(data.keys())

# Access a variable (example: 'myVar')
my_var = data['ControlSignal']
print(my_var)
print(my_var.shape)
