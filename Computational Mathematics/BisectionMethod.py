# Root Finding Method
import math
import numpy as np
import scipy as sp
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
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.7, label='y=0')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()


def bisection_method(func, a, b, tol=1e-6, max_iter=100):
    """
    Bisection method to find the root of a function within a given interval.
    """
    # Check if the interval is valid
    if func(a) * func(b) >= 0:
        raise ValueError("The function must have opposite signs at the endpoints a and b")
    
    iter_count = 1
    root = None
    
    while iter_count <= max_iter:
        c = (a + b) / 2
        fc = func(c)
        
        # Check if root found or tolerance met
        if abs(fc) < tol or (b - a) / 2 < tol:
            root = c
            break
        
        # Update interval
        if func(a) * fc < 0:
            b = c
        else:
            a = c
        
        iter_count += 1
    
    if root is None:
        print(f"Warning! Exceeded the maximum number of iterations after {max_iter} iterations.")
        root = (a + b) / 2
    
    return root, iter_count

# Example usage:
if __name__ == "__main__":
    print("=" * 60)
    print("FUNCTION 1: f(x) = x² - x - 1")
    print("=" * 60)
    
    # Function 1
    func1 = lambda x: x**2 - x - 1
    plot_function(func1, -2, 3, "Function 1: f(x) = x² - x - 1")

    # Set intervals for Function 1
    a1_1, b1_1 = 1, 2    # First root (positive)
    a1_2, b1_2 = -1, 0   # Second root (negative)

    # Find roots for Function 1
    root1_1, iter1_1 = bisection_method(func1, a1_1, b1_1)
    root1_2, iter1_2 = bisection_method(func1, a1_2, b1_2)

    # SciPy reference for Function 1
    x0_1_1 = (a1_1 + b1_1)/2
    sp_result1_1 = sp.optimize.root(func1, x0_1_1)
    sp_root1_1 = sp_result1_1.x.item()

    x0_1_2 = (a1_2 + b1_2)/2
    sp_result1_2 = sp.optimize.root(func1, x0_1_2)
    sp_root1_2 = sp_result1_2.x.item()

    # Print results for Function 1
    print(f"\nBisection Method Results for Function 1:")
    print(f"Root 1: [{a1_1}, {b1_1}]; {iter1_1} iterations; {root1_1:0.8f}")
    print(f"Root 2: [{a1_2}, {b1_2}]; {iter1_2} iterations; {root1_2:0.8f}")
    
    print(f"\nSciPy Method Results for Function 1:")
    print(f"Root 1: x0={x0_1_1:0.1f}; {sp_root1_1:0.8f}")
    print(f"Root 2: x0={x0_1_2:0.1f}; {sp_root1_2:0.8f}")

    print("\n" + "=" * 60)
    print("FUNCTION 2: f(x) = x³ - x² - 2x + 1")
    print("=" * 60)
    
    # Function 2
    func2 = lambda x: x**3 - x**2 - 2*x + 1
    plot_function(func2, -2, 3, "Function 2: f(x) = x³ - x² - 2x + 1")

    # Set intervals for Function 2
    a2_1, b2_1 = -2, -1  # First root
    a2_2, b2_2 = 0, 1    # Second root
    a2_3, b2_3 = 1, 2    # Third root

    # Find roots for Function 2
    root2_1, iter2_1 = bisection_method(func2, a2_1, b2_1)
    root2_2, iter2_2 = bisection_method(func2, a2_2, b2_2)
    root2_3, iter2_3 = bisection_method(func2, a2_3, b2_3)

    # SciPy reference for Function 2
    x0_2_1 = (a2_1 + b2_1)/2
    sp_result2_1 = sp.optimize.root(func2, x0_2_1)
    sp_root2_1 = sp_result2_1.x.item()

    x0_2_2 = (a2_2 + b2_2)/2
    sp_result2_2 = sp.optimize.root(func2, x0_2_2)
    sp_root2_2 = sp_result2_2.x.item()

    x0_2_3 = (a2_3 + b2_3)/2
    sp_result2_3 = sp.optimize.root(func2, x0_2_3)
    sp_root2_3 = sp_result2_3.x.item()

    # Print results for Function 2
    print(f"\nBisection Method Results for Function 2:")
    print(f"Root 1: [{a2_1}, {b2_1}]; {iter2_1} iterations; {root2_1:0.8f}")
    print(f"Root 2: [{a2_2}, {b2_2}]; {iter2_2} iterations; {root2_2:0.8f}")
    print(f"Root 3: [{a2_3}, {b2_3}]; {iter2_3} iterations; {root2_3:0.8f}")
    
    print(f"\nSciPy Method Results for Function 2:")
    print(f"Root 1: x0={x0_2_1:0.1f}; {sp_root2_1:0.8f}")
    print(f"Root 2: x0={x0_2_2:0.1f}; {sp_root2_2:0.8f}")
    print(f"Root 3: x0={x0_2_3:0.1f}; {sp_root2_3:0.8f}")