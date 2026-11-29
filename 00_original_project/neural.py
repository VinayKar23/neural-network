import random
import math
import numpy as np
import matplotlib.pyplot as plt

def initialize(hidden_size):
    w_i_to_h = [[random.uniform(-0.1, 0.1) for _ in range(1)] for _ in range(hidden_size)]
    b_i_to_h = [0] * hidden_size
    
    w_h_to_o = [random.uniform(-0.1, 0.1) for _ in range(hidden_size)]
    b_h_to_o = [0]
    
    return w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o

# def ReLU(x): 
#     return [max(0, elem) for elem in x] 

# def ReLU_derivative(x): 
#     return [1 if elem > 0 else 0 for elem in x]

# def forward_pass(X, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o):
#     if isinstance(X, (int, float)):
#         X = [X]
    
#     hidden_layer_input = [sum(x * w for x, w in zip(X, weights)) + b for weights, b in zip(w_i_to_h, b_i_to_h)]
#     hidden_layer_output = ReLU(hidden_layer_input)
    
#     output_layer_input = sum(h * w for h, w in zip(hidden_layer_output, w_h_to_o)) + b_h_to_o[0]
    
#     return hidden_layer_output, output_layer_input

# def backward_pass(X, Y, hidden_output, output_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, learning_rate = 2.5e-3):
#     output_errors = [y - output_output for y in Y]
#     output_gradients = [error * 1 for error in output_errors]
    
#     for i in range(len(w_h_to_o)):
#         w_h_to_o[i] += learning_rate * output_gradients[0] * hidden_output[i]
#     b_h_to_o[0] += learning_rate * output_gradients[0]
    
#     hidden_errors = [output_gradients[0] * w_h_to_o[i] for i in range(len(w_h_to_o))]
#     hidden_gradients = [hidden_errors[i] * ReLU_derivative([hidden_output[i]])[0] for i in range(len(hidden_output))]
   
#     for i in range(len(w_i_to_h)):
#         w_i_to_h[i][0] += learning_rate * hidden_gradients[i] * X[0]
    
#     for j in range(len(b_i_to_h)):
#         b_i_to_h[j] += learning_rate * hidden_gradients[j]

def sigmoid(x):
    return [1 / (1 + math.exp(-elem)) for elem in x]

def sigmoid_derivative(x):
    return [elem * (1 - elem) for elem in x]

def forward_pass(X, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o):
    if isinstance(X, (int, float)):
        X = [X]
    
    # Hidden layer computation with Sigmoid
    hidden_layer_input = [sum(x * w for x, w in zip(X, weights)) + b for weights, b in zip(w_i_to_h, b_i_to_h)]
    hidden_layer_output = sigmoid(hidden_layer_input)
    
    # Output layer computation (same as before)
    output_layer_input = sum(h * w for h, w in zip(hidden_layer_output, w_h_to_o)) + b_h_to_o[0]
    
    return hidden_layer_output, output_layer_input

def backward_pass(X, Y, hidden_output, output_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, learning_rate = 2.5e-5):
    # Error calculation for output
    output_errors = [y - output_output for y in Y]
    output_gradients = [error * 1 for error in output_errors]  # Derivative is 1 for linear output

    # Update weights and biases for output layer
    for i in range(len(w_h_to_o)):
        w_h_to_o[i] += learning_rate * output_gradients[0] * hidden_output[i]
    b_h_to_o[0] += learning_rate * output_gradients[0]
    
    # Error calculation for hidden layer
    hidden_errors = [output_gradients[0] * w_h_to_o[i] for i in range(len(w_h_to_o))]
    hidden_gradients = [hidden_errors[i] * sigmoid_derivative([hidden_output[i]])[0] for i in range(len(hidden_output))]

    # Update weights and biases for input to hidden layer
    for i in range(len(w_i_to_h)):
        w_i_to_h[i][0] += learning_rate * hidden_gradients[i] * X[0]
    
    for j in range(len(b_i_to_h)):
        b_i_to_h[j] += learning_rate * hidden_gradients[j]

# # Tanh activation function
# def Tanh(x): 
#     return [math.tanh(elem) for elem in x]

# # Derivative of the Tanh function
# def Tanh_derivative(x): 
#     return [1 - math.tanh(elem) ** 2 for elem in x]

# # Forward pass with Tanh activation
# def forward_pass(X, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o):
#     if isinstance(X, (int, float)):
#         X = [X]
    
#     hidden_layer_input = [sum(x * w for x, w in zip(X, weights)) + b for weights, b in zip(w_i_to_h, b_i_to_h)]
#     hidden_layer_output = Tanh(hidden_layer_input)  # Use Tanh activation here
    
#     output_layer_input = sum(h * w for h, w in zip(hidden_layer_output, w_h_to_o)) + b_h_to_o[0]
    
#     return hidden_layer_output, output_layer_input

# # Backward pass with Tanh activation
# def backward_pass(X, Y, hidden_output, output_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h, learning_rate = 2.5e-5):
#     output_errors = [y - output_output for y in Y]
#     output_gradients = [error * 1 for error in output_errors]
    
#     # Update weights and biases for output layer
#     for i in range(len(w_h_to_o)):
#         w_h_to_o[i] += learning_rate * output_gradients[0] * hidden_output[i]
#     b_h_to_o[0] += learning_rate * output_gradients[0]
    
#     # Compute errors and gradients for hidden layer
#     hidden_errors = [output_gradients[0] * w_h_to_o[i] for i in range(len(w_h_to_o))]
#     hidden_gradients = [hidden_errors[i] * Tanh_derivative([hidden_output[i]])[0] for i in range(len(hidden_output))]  # Use Tanh derivative
    
#     # Update weights and biases for hidden layer
#     for i in range(len(w_i_to_h)):
#         w_i_to_h[i][0] += learning_rate * hidden_gradients[i] * X[0]
    
#     for j in range(len(b_i_to_h)):
#         b_i_to_h[j] += learning_rate * hidden_gradients[j]

# # x^2 + 1 on [0, 1]
# def create_data(n): 
#     X = [i / (n - 1) for i in range(n)] 
#     Y = [(x ** 2) + 1 for x in X]  
    
#     return X, Y

# # x^2 + 1 on [0, 10]
# def create_data(n): 
#     X = [i * 10 / (n - 1) for i in range(n)]
#     Y = [(x ** 2) + 1 for x in X]
    
#     return X, Y

# # sin(x) on [0, 1]
# def create_data(n): 
#     X = [i / (n - 1) for i in range(n)] 
#     Y = [math.sin(math.pi * x) for x in X]  
    
#     return X, Y

# # e^x on [0, 1]
# def create_data(n): 
#     X = [i / (n - 1) for i in range(n)]
#     Y = [math.exp(x) for x in X]
    
#     return X, Y

# # ln(x) on [0, 1]
# def create_data(n):
#     X = [(i + 1) / n for i in range(n)] 
#     Y = [math.log(x) for x in X]
    
#     return X, Y

# # sqrt(x) on [0,1]
# def create_data(n):
#     X = [i / (n - 1) for i in range(n)]
#     Y = [math.sqrt(x) for x in X]
    
#     return X, Y

# # floor(x) on [0, 10]
# def create_data(n):
#     X = np.linspace(0, 10, n)
#     Y = [np.floor(x) for x in X]
#     return X, Y

# # frac(x) on [0, 10]
# def create_data(n):
#     X = np.linspace(0, 10, n)
#     Y = [x - np.floor(x) for x in X]
#     return X, Y

# Step function on [0, 1]
def create_data(n):
    X = np.linspace(0, 1, n)
    Y = [0 if x < 0.5 else 1 for x in X]
    return X, Y

# def create_data(n):
#     X = np.linspace(0, 1, n)

#     Y = []
#     a = 0.45
#     b = 0.55
#     y0 = 1
#     for x in X:
#         if (x < a):
#             Y.append(0)
#         elif (a <= x <= b):
#             Y.append(((x - a) / (b - a)) * y0)
#         else: 
#             Y.append(y0)

#     return X, Y
            
# # Logistic map 
# def create_data(n):
#     r = 2.5
#     ite = 1000

#     X = [i for i in range(ite)]
#     Y = []

#     for i in X:
#         if (i == 0):
#             Y = [random.uniform(0.1, 0.9)]
#         else:
#             Y.append((r * Y[-1] * (1 - Y[-1])))
#     return X, Y

# # Random data prediction
# def create_data(n):
#     X = np.random.uniform(0, 1, n)
#     Y = (np.random.uniform(0, 100, n))

#     return X, Y

def split_data(X, Y):
    n = len(X)
    indices = list(range(n))
    random.shuffle(indices)
    
    train_size = int(0.8 * n) 
    train_indices = indices[:train_size]
    test_indices = indices[train_size:]
    
    X_train = [X[i] for i in train_indices]
    Y_train = [Y[i] for i in train_indices]
    
    X_test = [X[i] for i in test_indices]
    Y_test = [Y[i] for i in test_indices]
    
    return X_train, Y_train, X_test, Y_test

n = 100
X, Y = create_data(n)
X_train, Y_train, X_test, Y_test = split_data(X, Y)

hidden_size = 50
w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o = initialize(hidden_size)

num_epochs = 1000

for epoch in range(num_epochs):
    for x, y in zip(X_train, Y_train):
        hidden_output, network_output = forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)
        backward_pass([x], [y], hidden_output, network_output, w_h_to_o, b_h_to_o, w_i_to_h, b_i_to_h)

    if epoch % 100 == 0:
        loss = sum((y - forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)[1]) ** 2 for x, y in zip(X_train, Y_train)) / len(X_train)
        print(f"Epoch {epoch}, Loss: {loss}")

for x, y in zip(X_test, Y_test):
    hidden_output, network_output = forward_pass(x, w_i_to_h, b_i_to_h, w_h_to_o, b_h_to_o)
    print(f"Test Input: {x}, Actual Output: {y}, Network Output: {network_output}")
