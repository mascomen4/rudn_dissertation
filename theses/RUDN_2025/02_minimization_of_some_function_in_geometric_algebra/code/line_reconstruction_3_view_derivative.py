import numpy as np
from kingdon import Algebra, symbols
import sympy
import scipy.optimize
from matplotlib import pyplot as plt
from geometric_utils import *


def loss_function(plane1, plane2, plane3):
    # return plane1.dual().op(plane2.dual()).op(plane3.dual()).norm().values()[0]
    arg = plane1.dual().op(plane2.dual()).op(plane3.dual())
    loss = arg.sp(arg.reverse())
    return loss.values()[0]


def lf_der_point(der_direction, plane1, plane2, CRot, params, point, direction):

    K = plane1.dual().op(plane2.dual())
    f, = params
    angle, rotation_blade, translation = CRot
    # camera transform is already applied to "point" and "direction"
    arg1 = e4.op(f).op(direction) + e4.op(point).op(direction)
    der_direction_C = camera_transform(angle, rotation_blade, translation, der_direction)
    arg2 = e4.op(der_direction_C).op(direction)
    # c1 = camera_transform(angle, rotation_blade, translation, arg1)
    c1 = arg1.dual()
    # c2 = camera_transform(angle, rotation_blade, translation, arg2)
    c2 = arg2.dual()
    c2 = c2.reverse()
    # derivative = 2 * norm_squared(K) * c1.sp(c2)
    derivative = norm_squared(K) * c1.sp(c2)

    return derivative.values()[0]


def unpack_point_direction(x):
    p1 = x[0:2]
    d1 = x[2:4]
    p2 = x[4:6]
    d2 = x[6:8]
    p3 = x[8:10]
    d3 = x[10:]
    return p1, d1, p2, d2, p3, d3


def fun(x):
    global i
    p1, d1, p2, d2, p3, d3 = unpack_point_direction(x)
    plane1, plane2, plane3 = gen_planes(p1, d1, p2, d2, p3, d3)  # in general position

    # if i == 0:
    print(plane1, '\n', plane2, '\n', plane3)
    # i += 1
    loss = loss_function(plane1, plane2, plane3)
    return loss * 1000


def fun_reduced(x):
    p1 = x[0:2].tolist()
    p2 = x[2:4].tolist()
    p3 = x[4:].tolist()
    d1 = [-0.6, -0.5]
    d2 = [-0.45, -0.5]
    d3 = [-0.51, -0.5]
    concat = p1 + d1 + p2 + d2 + p3 + d3
    x_full = np.array(concat)
    return fun(x_full)


def fun_last_line(x):
    p1 = [0.51, 0.49]
    d1 = [-0.6, -0.5]
    p2 = [0.5, 0.5]
    d2 = [-0.45, -0.5]
    p3 = x[:2].tolist()
    d3 = x[2:].tolist()
    concat = p1 + d1 + p2 + d2 + p3 + d3
    x_full = np.array(concat)
    return fun(x_full)


i = 0


# Camera transformations A, B, C. A is identity.
def gen_planes(p1, d1, p2, d2, p3, d3):
    # define transformation B
    angleB = 30 / 2 / 180 * np.pi  # degrees to radians. remember there's half the angle in the formula
    rotation_blade = e13
    translationB = -0.3 * e2

    # define transformation C w.r.t. to origin (camera position A)
    angleC = 60 / 2 / 180 * np.pi
    translationC = -0.5 * e2

    # define a line in position A
    focal_length = 1
    focal_direction = e1
    f_boldA = focal_length * focal_direction
    pA_image = p1[0] * e2 + p1[1] * e3
    directionA_image = d1[0] * e2 + d1[1] * e3

    # define a line in position B
    f_boldB = camera_transform(-angleB, rotation_blade, -translationB, f_boldA)  # to actually transform as camera
    pB_image = p2[0] * e2 + p2[1] * e3
    pB_image = camera_transform(angleB, rotation_blade, translationB, pB_image)
    directionB_image = d2[0] * e2 + d2[1] * e3
    directionB_image = camera_transform(angleB, rotation_blade, translationB, directionB_image)

    # define a line in position C
    f_boldC = camera_transform(-angleC, rotation_blade, -translationC, f_boldA)
    pC_image = p3[0] * e2 + p3[1] * e3
    pC_image = camera_transform(angleC, rotation_blade, translationC, pC_image)
    directionC_image = d3[0] * e2 + d3[1] * e3
    directionC_image = camera_transform(angleC, rotation_blade, translationC, directionC_image)

    # Build the plane A
    pA = e4 + f_boldA + pA_image
    lineA = pA.op(directionA_image)  # formula from the document
    planeA = e4.op(lineA)
 
    # Build the plane B
    pB = e4 + f_boldB + pB_image
    lineB = pB.op(directionB_image)  # in general position
    planeB = e4.op(lineB)

    # Build the plane C
    pC = e4 + f_boldC + pC_image
    lineC = pC.op(directionC_image)
    planeC = e4.op(lineC)

    # if i == 0:
    print(f_boldA, '\n', f_boldB, '\n', f_boldC)


    # TODO: Finish the viz of found derivative w.r.t. point movement.
    # ------!
    CRot = [angleC, rotation_blade, translationC]
    Params = [f_boldC]
    der_mags = []
    losses = [] 
    # psC_image = []
    N = 100
    shift = np.linspace(-100,100,N)
    for i in range(N):
        # point = np.array([p3[0], p3[1]+shift[i]])
        point = np.array([p3[0]+shift[i], p3[1]])
        pC_image = point[0] * e2 + point[1] * e3

        pC_image = camera_transform(angleC, rotation_blade, translationC, pC_image)
        gradient = []
        gradient.append(lf_der_point(e1, planeA, planeB, CRot, Params, pC_image, directionC_image))
        gradient.append(lf_der_point(e2, planeA, planeB, CRot, Params, pC_image, directionC_image))
        gradient.append(lf_der_point(e3, planeA, planeB, CRot, Params, pC_image, directionC_image))
        gradient.append(lf_der_point(e4, planeA, planeB, CRot, Params, pC_image, directionC_image))
        gradient = np.array(gradient, dtype=np.float32)
        # print(gradient)
        # der_mag = np.linalg.norm(gradient)
        der_mags.append(gradient)

        pC = e4 + f_boldC + pC_image
        lineC = pC.op(directionC_image)
        planeC = e4.op(lineC)
        loss = loss_function(planeA, planeB, planeC)
        losses.append(loss)
    
    der_mags = np.array(der_mags)
    losses = np.array(losses)

    numerical_derivatives = np.zeros_like(losses)
    numerical_derivatives[:-1] = losses[1:] - losses[:-1]

    fig = plt.figure(0)
    ax = fig.add_subplot(1,1,1)
    ax.plot(shift, der_mags[:, 0], label="Shift vs Derivative e1")
    ax.plot(shift, der_mags[:, 1], label="Shift vs Derivative e2")
    ax.plot(shift, der_mags[:, 2], label="Shift vs Derivative e3")
    ax.plot(shift, der_mags[:, 3], label="Shift vs Derivative e4")
    ax.plot(shift, np.sum(der_mags, axis=1), label="Shift vs Derivative")
    ax.plot(shift, numerical_derivatives, label="Shift vs Numerical Derivative")
    ax.grid()
    plt.legend()

    fig1 = plt.figure(1)
    ax = fig1.add_subplot(1,1,1)
    ax.plot(shift, losses, label="Shift vs Loss")
    ax.grid()
    plt.legend()

    plt.show()
    # ------!

    return planeA, planeB, planeC



# 6 params are optimized. scipy.optimize.minimize() fails to minimize with 12 params.
def joint_optimization():
    # x0 = np.array([0.51, 0.49, -0.6, -0.5, 0.5, 0.5, -0.45, -0.5, 0.49, 0.5, -0.51, -0.5])
    # print(x0.shape)
    # print(x0)
    x0 = np.array([0.51, 0.49, 0.5, 0.5, 0.49, 0.5])
    # loss = fun(x0)
    # print(loss)

    # x0[0] = 0.49
    # loss = fun(x0)
    # print(loss)

    # p1, d1, p2, d2, p3, d3 = unpack_point_direction(x0)
    # viz_2d_lines(p1, d1, p2, d2, p3, d3)

    res = scipy.optimize.minimize(fun_reduced, x0, method="Nelder-Mead", options={"fatol": 1e-6, "adaptive": True,
                                                                          "xatol": 1e-6}, tol=1e-6)
    print(res)

    # xfound = res.x
    # p1, d1, p2, d2, p3, d3 = unpack_point_direction(xfound)
    # viz_2d_lines(p1, d1, p2, d2, p3, d3)


# In our formulas, x is point, u is direction.
# def fun_der(x):
    


def last_line_optimize():
    p1 = np.array([0.5, 0.5])
    d1 = np.array([-0.5, -0.5])
    p2 = np.array([0.71, 0.49])
    d2 = np.array([-0.2, -0.5])
    x0 = np.array([0.45, 0.55, -0.45, -0.6])  # third line parametrization
    p3 = x0[:2]
    d3 = x0[2:]
    viz_2d_lines(p1, d1, p2, d2, p3, d3)

    res = scipy.optimize.minimize(fun_last_line, x0, method="Nelder-Mead", options={"fatol": 1e-6, "adaptive": True,
                                                                          "xatol": 1e-6}, tol=1e-6)
    print(res)
    x = res.x
    p3 = x[:2]
    d3 = x[2:]
    viz_2d_lines(p1, d1, p2, d2, p3, d3)


if __name__ == "__main__":
    # last_line_optimize()

    p1 = np.array([0.5, 0.5])
    d1 = np.array([-0.5, -0.5])
    p2 = np.array([0.71, 0.49])
    d2 = np.array([-0.2, -0.5])
    x0 = np.array([0.45, 0.55, -0.45, -0.6])  # third line parametrization
    p3 = x0[:2]
    d3 = x0[2:]
    fun_last_line(x0)