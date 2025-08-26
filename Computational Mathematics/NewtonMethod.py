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

def newton_method(func, grad, x0, tol=1e-6, max_iter=100):
    '''Approximate solution of f(x)=0 by Newton-Raphson's method.'''
    
    iter_count = 1
    root = x0
    
    while iter_count <= max_iter:
        f_val = func(root)
        g_val = grad(root)
        
        # Check for mathematical error
        if abs(g_val) <= 1e-12:
            print("Mathematical Error! Found root may not be correct.")
            return root, iter_count
        
        # Newton-Raphson update
        root = root - f_val / g_val
        
        # Check convergence
        if abs(func(root)) < tol:
            return root, iter_count
        
        iter_count += 1
    
    print(f"Warning! Exceeded the maximum number of iterations after {max_iter} iterations.")
    return root, iter_count


# Main Driver Function:
if __name__ == "__main__":
    print("=" * 60)
    print("FUNCTION 1: f(x) = x² - x - 1")
    print("=" * 60)
    
    # Function 1
    func1 = lambda x: x**2 - x - 1
    grad1 = lambda x: 2*x - 1
    plot_function(func1, -2, 3, "Function 1: f(x) = x² - x - 1")

    # Initial guesses for Function 1
    x0_1_1 = 1.5   # Initial guess for 1st root
    x0_1_2 = -0.5  # Initial guess for 2nd root

    # Find roots for Function 1
    root1_1, iter1_1 = newton_method(func1, grad1, x0_1_1)
    root1_2, iter1_2 = newton_method(func1, grad1, x0_1_2)

    # SciPy reference for Function 1
    sp_result1_1 = sp.optimize.root(func1, x0_1_1)
    sp_root1_1 = sp_result1_1.x.item()
    sp_result1_2 = sp.optimize.root(func1, x0_1_2)
    sp_root1_2 = sp_result1_2.x.item()

    # Print results for Function 1
    print(f"\nNewton's Method Results for Function 1:")
    print(f"Root 1: x0={x0_1_1:0.1f}; {iter1_1} iterations; {root1_1:0.8f}")
    print(f"Root 2: x0={x0_1_2:0.1f}; {iter1_2} iterations; {root1_2:0.8f}")
    
    print(f"\nSciPy Method Results for Function 1:")
    print(f"Root 1: x0={x0_1_1:0.1f}; {sp_root1_1:0.8f}")
    print(f"Root 2: x0={x0_1_2:0.1f}; {sp_root1_2:0.8f}")

    print("\n" + "=" * 60)
    print("FUNCTION 2: f(x) = x³ - x² - 2x + 1")
    print("=" * 60)
    
    # Function 2
    func2 = lambda x: x**3 - x**2 - 2*x + 1
    grad2 = lambda x: 3*x**2 - 2*x - 2
    plot_function(func2, -2, 3, "Function 2: f(x) = x³ - x² - 2x + 1")

    # Initial guesses for Function 2
    x0_2_1 = -1.0  # Initial guess for 1st root
    x0_2_2 = 0.5   # Initial guess for 2nd root
    x0_2_3 = 1.5   # Initial guess for 3rd root

    # Find roots for Function 2
    root2_1, iter2_1 = newton_method(func2, grad2, x0_2_1)
    root2_2, iter2_2 = newton_method(func2, grad2, x0_2_2)
    root2_3, iter2_3 = newton_method(func2, grad2, x0_2_3)

    # SciPy reference for Function 2
    sp_result2_1 = sp.optimize.root(func2, x0_2_1)
    sp_root2_1 = sp_result2_1.x.item()
    sp_result2_2 = sp.optimize.root(func2, x0_2_2)
    sp_root2_2 = sp_result2_2.x.item()
    sp_result2_3 = sp.optimize.root(func2, x0_2_3)
    sp_root2_3 = sp_result2_3.x.item()

    # Print results for Function 2
    print(f"\nNewton's Method Results for Function 2:")
    print(f"Root 1: x0={x0_2_1:0.1f}; {iter2_1} iterations; {root2_1:0.8f}")
    print(f"Root 2: x0={x0_2_2:0.1f}; {iter2_2} iterations; {root2_2:0.8f}")
    print(f"Root 3: x0={x0_2_3:0.1f}; {iter2_3} iterations; {root2_3:0.8f}")
    
    print(f"\nSciPy Method Results for Function 2:")
    print(f"Root 1: x0={x0_2_1:0.1f}; {sp_root2_1:0.8f}")
    print(f"Root 2: x0={x0_2_2:0.1f}; {sp_root2_2:0.8f}")
    print(f"Root 3: x0={x0_2_3:0.1f}; {sp_root2_3:0.8f}")