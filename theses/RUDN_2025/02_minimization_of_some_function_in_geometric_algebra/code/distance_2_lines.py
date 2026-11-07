import numpy as np

alg = Algebra(4, 0)  # e4 is e0
locals().update(alg.blades)


def dist_2_lines(line1_u, line1_p, line2_u, line2_p):
    return ((line1_p - line2_p).op(line1_u).op(line2_u)) / (line1_u.op(line2_u))


if __name__ == "__main__":
    line1_u = e3
    line1_p = e1
    line2_u = e3
    line2_p = -e1
    dist_2_lines()