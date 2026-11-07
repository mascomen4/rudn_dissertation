import numpy as np
from kingdon import Algebra, symbols
import sympy


if __name__ == "__main__":
    alg = Algebra(3, 0, 0)
    locals().update(alg.blades)
    v = 1 * e1 + 0 * e2 + 0 * e3
    angle = 45 / 2 / 180 * np.pi
    rotation_blade = e13
    rotor = sympy.cos(angle) - rotation_blade * sympy.sin(angle)
    rotor_inv = sympy.cos(angle) + rotation_blade * sympy.sin(angle)
    rot45 = rotor.gp(v).gp(rotor_inv)
    rot90 = rotor.gp(rot45).gp(rotor_inv)
    print(rot45, rot90)

