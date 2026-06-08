import numpy as np
a = np.array([1, 2, 3, 4, 5])
b = np.array([10, 20, 30, 40, 50])
print("First three elements of a:", a[:3])
print("Last two elements of b:", b[2:5])
c=np.arange(1,25,2)
print("original array",c)
print("Reshaping to 3x3 matrix",c.reshape(3,4))