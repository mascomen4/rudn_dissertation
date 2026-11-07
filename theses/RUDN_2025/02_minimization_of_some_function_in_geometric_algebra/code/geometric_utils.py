import numpy as np
from kingdon import Algebra, symbols
from matplotlib import pyplot as plt
import sympy

alg = Algebra(4, 0)  # e4 is e0
locals().update(alg.blades)


# rotation_blade corresponds to a rotation plane
# transforms an object such as if it would be viewed from camera with transformation(angle, rotation_blade, translation)
def camera_transform(angle, rotation_blade, transl, point):
    angle = -angle
    transl = -transl
    rotor = sympy.cos(angle) - rotation_blade * sympy.sin(angle)
    rotor_inv = sympy.cos(angle) + rotation_blade * sympy.sin(angle)
    rotated_point = rotor.gp(point).gp(rotor_inv)
    return rotated_point + transl.op(e4.lc(rotated_point))


def norm_squared(multivector):
    return multivector.sp(multivector.reverse())


def viz_2d_lines(p1, d1, p2, d2, p3=None, d3=None):
    fig = plt.figure(1, (10, 10))
    ax = fig.add_subplot(1, 1, 1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    if p3 is not None:
        ax.plot([p1[0], p1[0] + d1[0]], [p1[1], p1[1] + d1[1]], [p2[0], p2[0] + d2[0]], [p2[1], p2[1] + d2[1]],
                [p3[0], p3[0] + d3[0]], [p3[1], p3[1] + d3[1]])
    else:
        ax.plot([p1[0], p1[0] + d1[0]], [p1[1], p1[1] + d1[1]], [p2[0], p2[0] + d2[0]], [p2[1], p2[1] + d2[1]])
    ax.grid()
    plt.show()