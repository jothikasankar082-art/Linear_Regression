import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

x = train_df["x"].values.reshape(-1, 1)
t = train_df["t"].values.reshape(-1, 1)

x_test = test_df["x"].values.reshape(-1, 1)
t_test = test_df["t"].values.reshape(-1, 1)

# training
degree = 1
powers = np.arange(degree + 1)

Phi = x ** powers
Phi[:, 0] = 1

pseudo = np.linalg.inv(Phi.T @ Phi) @ Phi.T
w = pseudo @ t

y_train = Phi @ w

mse_train = 0.5 * np.mean((y_train - t) ** 2)
rmse_train = np.sqrt(mse_train)

print("Polynomial Degree:", degree)
print("Optimal Weight Vector w:\n", w)
print("Training MSE:", mse_train)
print("Training RMSE:", rmse_train)

# testing
Phi_test = x_test ** powers
Phi_test[:, 0] = 1

y_test = Phi_test @ w

mse_test = 0.5 * np.mean((y_test - t_test) ** 2)
rmse_test = np.sqrt(mse_test)

print("\nTesting MSE:", mse_test)
print("Testing RMSE:", rmse_test)

# plotting
plt.scatter(x, t, label="Training Data")
plt.scatter(x_test, t_test, color="green", label="Testing Data")

x_plot = np.linspace(x.min(), x.max(), 200).reshape(-1, 1)
Phi_plot = x_plot ** powers
Phi_plot[:, 0] = 1
y_plot = Phi_plot @ w

plt.plot(x_plot, y_plot, color="red", label="Regression Line")

plt.xlabel("x")
plt.ylabel("t")
plt.title("Linear Regression using Design Matrix & Pseudo-Inverse")
plt.legend()
plt.show()
