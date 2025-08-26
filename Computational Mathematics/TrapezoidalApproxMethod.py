import numpy as np
import matplotlib.pyplot as plt

def plot_function(func, a, b, title):
    """
    This function plot the graph of the input func 
    within the given interval [a,b).
    """
    x = np.linspace(a, b, 400)
    y = func(x)
    
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, label='f(x)')
    plt.fill_between(x, y, alpha=0.3)
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()

def trapezoidal_approx(func, a, b, N):
    '''Compute the Trapezoidal Approximation of Definite Integral.'''
    dx = (b - a) / N
    x = np.linspace(a, b, N + 1)
    y = func(x)
    result = 0.5 * dx * (y[0] + 2 * np.sum(y[1:-1]) + y[-1])
    return result

if __name__ == "__main__":
    # Different partition sizes for testing
    N_values = [10, 30, 50, 100, 500]
    
    print("=" * 60)
    print("FUNCTION 1: f(x) = x/(x²+1) on [0, 5]")
    print("=" * 60)
    
    # Function 1
    func_1 = lambda x: x/(x**2 + 1)
    antiderivative_1 = lambda x: 0.5 * np.log(1 + x**2)
    a1, b1 = 0, 5

    plot_function(func_1, a1, b1, "Function 1: f(x) = x/(x²+1) on [0, 5]")
    
    analytical_1 = antiderivative_1(b1) - antiderivative_1(a1)
    
    print("N\tTrapezoidal\tAnalytical\tAbsolute Error")
    print("-" * 50)
    
    for N in N_values:
        trapezoidal_1 = trapezoidal_approx(func_1, a1, b1, N)
        error_1 = abs(trapezoidal_1 - analytical_1)
        print(f"{N}\t{trapezoidal_1:.6f}\t{analytical_1:.6f}\t{error_1:.8f}")

    print("\n" + "=" * 60)
    print("FUNCTION 2: f(x) = e^x on [0, 5]")
    print("=" * 60)
    
    # Function 2
    func_2 = lambda x: np.exp(x)
    antiderivative_2 = lambda x: np.exp(x)
    a2, b2 = 0, 5

    plot_function(func_2, a2, b2, "Function 2: f(x) = e^x on [0, 5]")
    
    analytical_2 = antiderivative_2(b2) - antiderivative_2(a2)
    
    print("N\tTrapezoidal\tAnalytical\tAbsolute Error")
    print("-" * 50)
    
    for N in N_values:
        trapezoidal_2 = trapezoidal_approx(func_2, a2, b2, N)
        error_2 = abs(trapezoidal_2 - analytical_2)
        print(f"{N}\t{trapezoidal_2:.6f}\t{analytical_2:.6f}\t{error_2:.8f}")