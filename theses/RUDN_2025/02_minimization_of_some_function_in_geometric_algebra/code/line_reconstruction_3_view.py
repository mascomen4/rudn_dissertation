import numpy as np
from kingdon import Algebra, symbols
import sympy
import scipy.optimize
from matplotlib import pyplot as plt
from geometric_utils import *


def loss_function(plane1, plane2, plane3):
    return plane1.dual().op(plane2.dual()).op(plane3.dual()).norm().values()[0]


def unpack_point_direction(x):
    p1 = x[0:2]
    d1 = x[2:4]
    p2 = x[4:6]
    d2 = x[6:8]
    p3 = x[8:10]
    d3 = x[10:]
    return p1, d1, p2, d2, p3, d3


i = 0


# Camera transformations A, B, C. A is identity.
def gen_planes(p1, d1, p2, d2, p3, d3, log=True):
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
    if log:
        print(f_boldA, '\n', f_boldB, '\n', f_boldC)

    return planeA, planeB, planeC


def fun(x, log=True):
    global i
    p1, d1, p2, d2, p3, d3 = unpack_point_direction(x)
    plane1, plane2, plane3 = gen_planes(p1, d1, p2, d2, p3, d3)  # in general position
    # if i == 0:
    if log:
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


def fun_last_line(x, log=True):
    p1 = [0.51, 0.49]
    d1 = [-0.6, -0.5]
    p2 = [0.5, 0.5]
    d2 = [-0.45, -0.5]
    p3 = x[:2].tolist()
    d3 = x[2:].tolist()
    concat = p1 + d1 + p2 + d2 + p3 + d3
    x_full = np.array(concat)
    return fun(x_full, log)


# 6 params are optimized. scipy.optimize.minimize() fails to minimize with 12 params.
def joint_optimization(log=True):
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
    if log:
        print(res)

    # xfound = res.x
    # p1, d1, p2, d2, p3, d3 = unpack_point_direction(xfound)
    # viz_2d_lines(p1, d1, p2, d2, p3, d3)


def last_line_optimize(viz=True, log=True):
    p1 = np.array([0.5, 0.5])
    d1 = np.array([-0.5, -0.5])
    p2 = np.array([0.71, 0.49])
    d2 = np.array([-0.2, -0.5])
    x0 = np.array([0.45, 0.55, -0.45, -0.6])  # third line parametrization
    p3 = x0[:2]
    d3 = x0[2:]
    if viz: 
        viz_2d_lines(p1, d1, p2, d2, p3, d3)

    lf = lambda x : fun_last_line(x, log)

    res = scipy.optimize.minimize(lf, x0, method="Nelder-Mead", options={"fatol": 1e-6, "adaptive": True,
                                                                          "xatol": 1e-6}, tol=1e-6)
    if log:
        print(res)
    x = res.x
    p3 = x[:2]
    d3 = x[2:]
    if viz:
        viz_2d_lines(p1, d1, p2, d2, p3, d3)


def plot_loss_func(parameter="point"):
    # if parameter == "point":
    #
    # elif parameter == "direction":
    #
    # else:
    #     print("plot_loss_func(). Invalid parameter.")
    #     return
    # p1 = np.array([0.5, 0.5])
    # d1 = np.array([-0.5, -0.5])
    # p2 = np.array([0.71, 0.49])
    # d2 = np.array([-0.2, -0.5])
    
    func_vals = []
    p3_y = 0.45
    # d3 = np.array([-0.45, ])
    N = 1000
    d3_x = np.linspace(-2, 2, N)
    d3_y = -0.6
    p3_x = 0.45
    for i in range(N):
        loss = fun_last_line(np.array([p3_x, p3_y, d3_x[i], d3_y]), log=False)
        func_vals.append(loss)
    func_vals = np.array(func_vals)
    fig = plt.figure(0)
    plt.plot(d3_x, func_vals)
    plt.grid()
    plt.show()
    fig.savefig("loss_func_error_xcoord_direction_variation.png", bbox_inches="tight")


if __name__ == "__main__":
    last_line_optimize(viz=False, log=False)
    plot_loss_func()
    # path2 = "/mnt/ssdtb/work/experiments/sad_best_frame_selection/data/20240924/2024-09-23_20_14_20/frame2.raw"
    # path3 = "/mnt/ssdtb/work/experiments/sad_best_frame_selection/data/20240924/2024-09-23_20_14_20/frame3.raw"
    # img2 = np.fromfile(path2, np.int16)
    # img2 = img2.reshape((3000, -1))
    # img2 = np.clip(img2 - 256, 0, 4095)
    # img3 = np.fromfile(path3, np.int16)
    # plt.imshow(img2[::2, ::2])