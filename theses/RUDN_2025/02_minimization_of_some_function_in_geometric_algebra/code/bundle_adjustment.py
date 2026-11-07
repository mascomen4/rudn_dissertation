import numpy as np
from kingdon import Algebra, symbols
from matplotlib import pyplot as plt


alg = Algebra(3, 0)
locals().update(alg.blades)


def fun(x, u):
    x1 = 2 * e2 + e3
    u1 = e1 + e2
    l1 = x1.op(u1)
    l2 = x.op(u)
    val = (l1).sp(l2) / (l1.norm() * l2.norm())
    return val.values()[0]


if __name__ == "__main__":
    N = 1000
    xx = np.linspace(-5, 5, N)
    xy = np.linspace(-5, 5, N)

    ux = np.linspace(-15, 15, N)
    uy = np.linspace(-15, 15, N)

    # u = e1 + e2
    x = 2 * e2 + e3

    fun_vals = []
    for i in range(N):
        # x = xx[i] * e1 + e2
        # u = ux[i] * e1 + 0.2 * e2
        u = 0.2 * e1 + uy[i] * e2
        fun_vals.append(fun(x, u))


    fig = plt.figure(0)
    ax = fig.add_subplot(1,1,1)
    ax.grid()
    ax.plot(ux, fun_vals)
    plt.show()