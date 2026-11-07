import numpy as np
from kingdon import Algebra, symbols
from matplotlib import pyplot as plt
import sympy


alg = Algebra(3, 0)  # e3 is e0
locals().update(alg.blades)


# Generate primitives of a scene.
# class SceneGenerator():


# Returns a 2d array with angle, direction as axes. 
# Expects np.meshgrid result as input. 
def fun_angle_2d(angles_l1
                  ,angles_l2
                #  , directions_e1
                 ):
    # set up 3 lines and 3 angles between them
    nlines = 3
    angle = np.pi/4
    p1 = e3
    u1 = e1
    p2 = e3 + e1
    u2 = np.tan(np.pi/2 + angle) * e1 + e2
    p3 = e3
    u3 = np.tan(angle) * e1 + e2
    lines = [p1.op(u1), p2.op(u2), p3.op(u3)]
    angles_between_lines = [angle, angle, angle] # a(l1,l2), a(l2,l3), a(l3,l1)

    np.random.normal()

    # С учетом урезания области определения функции потерь (угол-угол), будет ли что-то оставаться на минимизацию?
    # Пример с двумя прямыми и углом: после урезания области определения, для любого направления прямой, можно подобрать 
    # угол приводящий разницу в ноль.

    N = len(angles_l1)
    vals = np.zeros((N, N))
    print("vals: \n", vals)
    for i in range(N):
        for j in range(N):
            # u1 = e1 +  directions_e1[i, j] * e2
            # l1 = p1.op(u1)
            # lines[0] = l1
            angles_between_lines[0] = angles_l1[i, j]
            angles_between_lines[1] = angles_l2[i, j]
            val = 0
            for il in range(nlines):
                l1 = lines[il]
                mod_idx = (il+1) % (nlines) # circular indexing (for last line)
                # print("Indexes: ", i, mod_idx)
                l2 = lines[mod_idx]
                # val += np.abs((l1.sp(l2) / (l1.norm() * l2.norm())).values()[0] - np.cos(angles_between_lines[i]))**2
                cosalpha = ( l1.sp(l2.reverse()) / (l1.norm() * l2.norm()) ).values()[0]
                val += np.abs(cosalpha - np.cos(angles_between_lines[il]))**2
                # print("acos: ", np.arccos(cosalpha) * 180 / np.pi)
            print("val: ", val, " i, j: ", i, j)
            vals[i, j] = val
    print(" vals: \n", vals)
    return vals


if __name__ == "__main__":
    a_l1 = np.linspace(-np.pi, np.pi, 40) # angles
    a_l2 = np.linspace(-np.pi, np.pi, 40) # angles
    y = np.linspace(-5, 5, 40)
    
    X, Y = np.meshgrid(a_l1, a_l2)
    print("Matrices: \n", X, '\n\n', Y)
    print((X==Y).all())
    Z = fun_angle_2d(X, Y)
    
    fig = plt.figure(figsize=(10, 8))
    ax = plt.axes(projection='3d')
    
    ax.plot_surface(X, Y, Z, cmap='cool', alpha=0.8)
    
    ax.set_title('3D Contour Plot of function(x, y) =\
                    sin(sqrt(x^2 + y^2))', fontsize=14)
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('y', fontsize=12)
    ax.set_zlabel('z', fontsize=12)
    
    plt.show()
