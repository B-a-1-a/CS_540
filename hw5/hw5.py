# add your code to this file
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy.linalg import inv #u can use this to compute the inverse of a matrix

if __name__ == "__main__":
    # Read in inputs
    filename = sys.argv[1]
    degree = int(sys.argv[2])
    learning_rate = float(sys.argv[3])
    iterations = int(sys.argv[4])

    # Read data
    df = pd.read_csv(filename)
    x = df.iloc[:, 0].values  # year
    y = df.iloc[:, 1].values  # days

    # Q1: Data Visualization
    plt.figure()
    plt.plot(x, y)
    plt.xlabel("Year")
    plt.ylabel("Number of Frozen Days")
    plt.savefig("data_plot.jpg")
    plt.close()

    # Q2: Data Normalization and Polynomial Features
    x_min = np.min(x)
    x_max = np.max(x)
    x_norm = (x - x_min) / (x_max - x_min)

    # Build augmented polynomial feature matrix: columns are [x^1, x^2, ..., x^m, 1]
    n = len(x_norm)
    X_tilde = np.zeros((n, degree + 1))
    for j in range(degree):
        X_tilde[:, j] = x_norm ** (j + 1)
    X_tilde[:, degree] = 1  # bias column

    print("Q2:")
    print(X_tilde)

    # Q3: Closed-Form Solution
    theta = inv(X_tilde.T @ X_tilde) @ (X_tilde.T @ y)
    print("Q3:")
    print(theta)

    # Q4: Gradient Descent
    # (a) Print theta every 10 iterations
    theta_gd = np.zeros(degree + 1)
    losses = []

    print("Q4a:")
    for t in range(iterations):
        # Print every 10 iterations (t mod 10 == 0) — before update
        if t % 10 == 0:
            print(theta_gd)

        # Compute predictions and gradient
        Y_hat = X_tilde @ theta_gd
        gradient = (1 / n) * (X_tilde.T @ (Y_hat - y))
        theta_gd = theta_gd - learning_rate * gradient

        # Compute and store MSE loss
        residual = X_tilde @ theta_gd - y
        loss = (1 / (2 * n)) * np.dot(residual, residual)
        losses.append(loss)

    # (b + c) Chosen learning rate and iterations for ice_data.csv with degree 3
    print("Q4b: " + str(0.1))
    print("Q4c: " + str(200))
    print("Q4d: I started with a small learning rate of 0.001 and gradually increased it while monitoring the loss. A learning rate of 0.1 decreased loss quickly without diverging, whereas larger values like 2.0 diverged. With a learning rate of 0.1, the gradient descent loss converged to within 10 of the closed-form loss in under 200 iterations.")

    # (e) Plot loss vs iteration
    plt.figure()
    plt.plot(range(iterations), losses)
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.savefig("loss_plot.jpg")
    plt.close()

    # Q5: Prediction
    x_test = 2023
    x_test_norm = (x_test - x_min) / (x_max - x_min)
    
    # Build feature vector for x_test
    x_test_tilde = np.zeros(degree + 1)
    for j in range(degree):
        x_test_tilde[j] = x_test_norm ** (j + 1)
    x_test_tilde[degree] = 1
    
    # Predict using theta from Q3
    y_hat = float(np.dot(x_test_tilde, theta))
    print("Q5: " + str(y_hat))

    # Q6: Rate of Change
    # (a) Compute dy/dx_tilde = w1 + 2*w2*x_tilde + 3*w3*x_tilde^2 + ... + m*wm*x_tilde^(m-1)
    rate_of_change = 0.0
    for j in range(degree):
        rate_of_change += (j + 1) * theta[j] * (x_test_norm ** j)
    print("Q6a: " + str(rate_of_change))
    print("Q6b: A negative value means the model predicts the number of ice days on Lake Mendota is decreasing around year 2023. A positive value would mean ice days are increasing. A near-zero value would indicate the trend is roughly flat, with little change expected.")