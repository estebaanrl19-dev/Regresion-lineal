import numpy as np
import matplotlib.pyplot as plt

x = np.array([1, 2, 3], dtype=float)
y = np.array([7, 9, 11], dtype=float)

w, b = 0.0, 0.0
alpha = 0.1
n = len(x)

for i in range(1000):
    y_hat = w * x + b
    error = y - y_hat
    dw = -(2 / n) * np.sum(x * error)
    db = -(2 / n)* np.sum(error)
    w = w - alpha * dw
    b = b - alpha * db
    if i % 100 == 0:
        print(f"paso {i}: w={w:.3f} b={b:.3f} MSE={np.mean(error**2):.4f}")

plt.scatter(x, y)
plt.plot(x, w * x + b, color="red")
plt.savefig("resultado.png")
plt.show
