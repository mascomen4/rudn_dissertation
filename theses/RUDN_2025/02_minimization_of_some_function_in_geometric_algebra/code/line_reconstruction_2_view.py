import numpy as np
from kingdon import Algebra, symbols
import scipy.optimize
from geometric_utils import *

# TODO: You should define the functions for mapping between objects in GA basis to objects in vector space basis.


def meet(blade1, blade2):
    return blade2.lc(e123).lc(blade1)


# This function was tested for line alignment viz. It works in that case.
def toPlucker(blade2):
    moment = np.array([blade2.e23, -blade2.e13, blade2.e12])
    direction = np.array([blade2.e14, blade2.e24, blade2.e34])
    return np.concatenate((direction, moment))


# Point parametrization tutorial: https://www.realtimerendering.com/resources/RTNews/html/rtnv11n1.html#art3
# Returns in homogeneous space
def point_from_plucker(plucker, t):
    U = plucker[:3]
    V = plucker[3:]
    p_begin = np.cross(V, U) + t * U
    UdotU = np.dot(U, U)
    # print("UdotU: ", UdotU)
    point = np.append(p_begin, UdotU)
    # print(point)
    return point


# Plucker Coordinates Tutorial: https://www.realtimerendering.com/resources/RTNews/html/rtnv11n1.html#art3
def two_points_from_plucker_line(plucker):
    point1 = point_from_plucker(plucker, 1)
    point2 = point_from_plucker(plucker, 2)
    return point1, point2


def loss_function(line1, line2):
    return line1.dual().op(line2.dual()).norm()


def gen_line_from_coeffs(a):
    line = a[0] * e12 + a[1] * e13 + a[2] * e14 + a[3] * e23 + a[4] * e24 + a[5] * e34
    return line


def lines_info(line1, line2):

    # define a line in position B
    # lineA_noised = lineA + (0.03 * e12 - 0.03 * e13 + 0.02 * e24 + 0.02 * e34)
    # lineA_noised_transformed = camera_transform(angle, rotation_blade, translation, lineA_noised)
    # lineB_noised = transformed_lineA + (-0.03 * e12 - 0.03 * e13 + 0.02 * e24 + 0.02 * e34)
    # print("Line A: ", lineA, "\nLine A noised: ", lineA_noised)
    # print("Line B: ", transformed_lineA, "\nLine B noised: ", lineB_noised, "\nLine A noised transformed: ",
    #       lineA_noised_transformed)
    #
    # print(lineB_noised.dual())
    #
    # pluckerA = toPlucker(lineA)
    # point1, point2 = two_points_from_plucker_line(pluckerA)
    # print("Two points extracted from Plucker coordiantes: ", point1, point2)

    pluckerB = toPlucker(line1)
    point1, point2 = two_points_from_plucker_line(pluckerB)
    p1 = point1[:3]/point1[3]
    p2 = point2[:3]/point2[3]
    print(f"Two points extracted from Plucker coordinates for line A noised transformed: ({p1[0]:0.2f}, {p1[1]:0.2f},"
          f" {p1[2]:0.2f}),({p2[0]:0.2f}," f" {p2[1]:0.2f}, {p2[2]:0.2f})")

    pluckerB = toPlucker(line2)
    point1, point2 = two_points_from_plucker_line(pluckerB)
    p1 = point1[:3] / point1[3]
    p2 = point2[:3] / point2[3]
    print(f"Two points extracted from Plucker coordinates for line B noised: ({p1[0]:0.2f}, {p1[1]:0.2f},"
          f" {p1[2]:0.2f}),({p2[0]:0.2f}," f" {p2[1]:0.2f}, {p2[2]:0.2f})")

    print("Loss function of line A noised transformed and of line B noised: ", loss_function(line1, line2))

    # print(lineA.keys())
    # print(lineA[e12])


def gen_aligned_lines(p1, d1, p2, d2):
    # define transformation B
    angle = 3 / 2 / 180 * np.pi
    rotation_blade = e13
    rotor_B = sympy.cos(angle) - rotation_blade * sympy.sin(angle)
    rotor_B_inv = sympy.cos(angle) + rotation_blade * sympy.sin(angle)
    translation = 0 * e2

    # define a line in position A
    focal_length = 1
    focal_direction = e1
    f_boldA = focal_length * focal_direction
    pA_image = p1[0] * e2 + p1[1] * e3
    directionA_image = d1[0] * e2 + d1[1] * e3

    # define a line in position B
    f_boldB = camera_transform(-angle, rotation_blade, -translation, f_boldA)  # to actually transform as camera
    pB_image = p2[0] * e2 + p2[1] * e3
    pB_image = camera_transform(angle, rotation_blade, translation, pB_image)
    directionB_image = d2[0] * e2 + d2[1] * e3
    directionB_image = camera_transform(angle, rotation_blade, translation, directionB_image)

    # Build the plane A
    image_planeA_dual = e4 - f_boldA
    image_planeA = image_planeA_dual.dual()
    pA = e4 + f_boldA + pA_image
    lineA = pA.op(directionA_image)
    # momentA = e4.lc(e4.op(lineA))
    # initial_planeA = e4.op(lineA)
    # rotated_momentA = rotor_B.gp(momentA).gp(rotor_B_inv)
    # transformed_planeA = (e4 + translation).op(rotated_momentA)
    # not sure. Rotation is exampled for point. Will it work out of the box for a line?
    transformed_lineA = camera_transform(angle, rotation_blade, translation, lineA)

    # Build the plane B
    image_planeB_dual = e4 - f_boldB
    pB = e4 + f_boldB + pB_image
    lineB = pB.op(directionB_image)
    # momentB = e4.lc(e4.op(lineB))

    # print(p)
    # print(direction_image)
    # print(lineA)
    # print(e4.ip(e4), e1.ip(e1), e2.ip(e2), e3.ip(e3))
    # print(e4.lc(e4.op(lineA)))
    # print(lineA.lc(e4))
    # print(initial_planeA)
    # print(transformed_planeA)
    # print(transformed_lineA)

    return transformed_lineA, lineB


def fun(x):
    p1 = x[:2]
    d1 = x[2:4]
    p2 = x[4:6]
    d2 = x[6:]
    line1, line2 = gen_aligned_lines(p1, d1, p2, d2)
    # print("Line 1 dual: ", line1.dual())
    return loss_function(line1, line2).values()[0] * 1000


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)

    x0 = np.array([0.51, 0.49, -0.6, -0.5, 0.5, 0.5, -0.45, -0.5])
    p1 = x0[:2]
    d1 = x0[2:4]
    p2 = x0[4:6]
    d2 = x0[6:8]
    viz_2d_lines(p1, d1, p2, d2)

    # lineA, lineB = gen_aligned_lines(x0[:2], x0[2:4], x0[4:6], x0[6:8])
    # lines_info(lineA, lineB)

    # res = fun(x0)
    # print(res, type(res), res.items(), res.keys(), res.values())

    res = scipy.optimize.minimize(fun, x0, method='Nelder-Mead')
    print(res)

    x0 = res.x
    p1 = x0[:2]
    d1 = x0[2:4]
    p2 = x0[4:6]
    d2 = x0[6:8]
    viz_2d_lines(p1, d1, p2, d2)
    # lineA, lineB = gen_aligned_lines(p1, d1, p2, d2)
    # lines_info(lineA, lineB)
