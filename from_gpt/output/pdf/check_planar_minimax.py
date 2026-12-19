"""Reproduce the three-line example in planar-minimax.pdf with Python 3.9+.

The analytic derivation is checked against a separate evaluation of the motor
sandwich using Lengyel's planar antiproduct. Sampling is a numerical check.
The proof that extremes suffice for this dataset is in the accompanying note.
"""
from math import sin, cos, sqrt, radians, isclose, hypot
from random import Random


# Signed, one-based output indices for the planar geometric antiproduct.
# Basis in row and column order: scalar, e1, e2, e3, e23, e31, e12, e321.
# A zero entry means a vanishing product. Source: Lengyel (2024), Table 3.11.
TABLE = (
    ( 0,  0,  0,  7, -2, -3,  0, 1),
    ( 0,  0,  0, -3, -1,  7,  0, 2),
    ( 0,  0,  0,  2, -7, -1,  0, 3),
    ( 7,  3, -2, -8,  6, -5, -1, 4),
    (-2, -1,  7, -6,  8, -4,  3, 5),
    (-3, -7, -1,  5,  4,  8, -2, 6),
    ( 0,  0,  0, -1, -3,  2,  0, 7),
    ( 1,  2,  3,  4,  5,  6,  7, 8),
)
# Source angle, target angle, angular bound in degrees, offset bound in mm.
PAIRS = ((0, 45, 5, .6), (90, 138, 3, .8), (45, 92.5, 3, .2))
ORIGIN = (0, 0, 0, 1, 0, 0, 0, 0)
ZERO = (0., 0.)


def antiproduct(left, right):
    out = [0.] * 8
    for value, row in zip(left, TABLE):
        if value:
            for coeff, idx in zip(right, row):
                if coeff and idx:
                    out[abs(idx)-1] += value * coeff * (1 if idx > 0 else -1)
    return tuple(out)


def motor(angle, shift):
    """Translate in source coordinates, then rotate (degrees)."""
    a, b = shift
    half = radians(angle) / 2
    turn = (0, 0, 0, sin(half), 0, 0, 0, cos(half))
    move = (0, -b/2, a/2, 0, 0, 0, 0, 1)
    return antiproduct(turn, move)


def image(m, obj):
    reverse = tuple(-x if i in (1, 2, 3) else x for i, x in enumerate(m))
    return antiproduct(antiproduct(m, obj), reverse)


def line(direction):
    a = radians(direction)
    return (0, 0, 0, 0, -sin(a), cos(a), 0, 0)


def incidence(point, transformed):
    """Absolute antiwedge, for a weight-one point and unit-normal line."""
    assert abs(point[3] - 1) < 1e-11
    assert abs(hypot(*transformed[4:6]) - 1) < 1e-11
    return abs(sum(x*y for x,y in zip(point[1:4], transformed[4:7])))


def pga_state(angle, shift):
    m = motor(angle, shift)
    return angle, image(m, ORIGIN), [image(m, line(row[0])) for row in PAIRS]


def fit(state):
    angle, _, lines = state
    return max(max(abs(src + angle - tgt)/alpha, incidence(ORIGIN, img)/beta)
               for img, (src,tgt,alpha,beta) in zip(lines, PAIRS))


def discrepancy(candidate, truth):
    q, _, lines = candidate
    p, intersection, _ = truth
    return max(max(abs(q-p)/alpha, incidence(intersection, img)/beta)
               for img, (_,_,alpha,beta) in zip(lines, PAIRS))


def analytic_score(q):
    """The two endpoint scores proved for these data, including angle."""
    width = .2 * sqrt(2)
    left, right = q - 45, 50 - q
    minus = cos(radians(left)) + (1.6/width - 1)*sin(radians(left))
    plus = cos(radians(right)) + (1.2/width - 1)*sin(radians(right))
    return max(minus, left/3), max(plus, right/3)


def balance(evaluator):
    low, high = 45., 50.
    for _ in range(55):
        mid = (low + high)/2
        left, right = evaluator(mid)
        if left < right:
            low = mid
        else:
            high = mid
    return (low + high)/2


def polygon():
    """Independently construct the vertices by intersecting strip boundaries."""
    strips = [(-sin(radians(src)), cos(radians(src)), width)
              for src,_,_,width in PAIRS]
    points = []
    for j, (a,b,w) in enumerate(strips):
        for c,d,s in strips[:j]:
            det = a*d - b*c
            if abs(det) < 1e-12:
                continue
            for r in (-w,w):
                for t in (-s,s):
                    x,y = (r*d-b*t)/det, (a*t-r*c)/det
                    if all(abs(i*x+k*y) <= h+1e-12 for i,k,h in strips):
                        points.append((x,y))
    assert len(points) == 6
    return points


def main():
    vertices = polygon()
    endpoints = [[pga_state(p,v) for v in vertices] for p in (45,50)]

    def motor_scores(q):
        candidate = pga_state(q, ZERO)
        return tuple(max(discrepancy(candidate, state) for state in group)
                     for group in endpoints)

    q_star = balance(analytic_score)
    check_angle = balance(motor_scores)
    assert abs(q_star - check_angle) < 1e-10
    print('Rotation (deg)    fit E       worst W    PGA cross-check')
    for q in (46.875, q_star, 47.5):
        score = max(analytic_score(q))
        check = max(motor_scores(q))
        assert abs(score - check) < 1e-11
        print(f'{q:13.8f}  {fit(pga_state(q,ZERO)):10.8f}  {score:10.8f}  {check:14.8f}')

    # Sweep interior angles to check the endpoint formula for this example.
    truths = [pga_state(45+j/40,v) for j in range(201) for v in vertices]
    assert max(map(fit, truths)) <= 1 + 1e-11
    rng = Random(1901)
    errors = []
    for q in [45+j/10 for j in range(51)] + [q_star, 46.875]:
        candidate = pga_state(q,ZERO)
        expected = max(analytic_score(q))
        forward = max(discrepancy(candidate,t) for t in truths)
        reverse = max(discrepancy(t,candidate) for t in truths)
        errors.append(abs(forward-expected))
        # Reverse positional part is at most 1. Its angular part can exceed 1.
        assert abs(reverse-max(1., (q-45)/3, (50-q)/3)) < 1e-11
        assert isclose(max(forward,reverse), expected, abs_tol=1e-11, rel_tol=0)
        # Nonzero admissible candidate shifts, as convex combinations.
        for _ in range(10):
            weights = [rng.random() for _ in vertices]
            shift = tuple(sum(w*v[i] for w,v in zip(weights, vertices))/sum(weights)
                          for i in range(2))
            off_center = pga_state(q, shift)
            assert fit(off_center) <= 1+1e-11
            assert max(discrepancy(off_center,t) for group in endpoints
                       for t in group) >= expected-1e-11
    print(f'Checked {len(errors)} candidate angles, {len(truths)} possible true motors each.')
    print(f'Largest absolute score discrepancy: {max(errors):.3g}')
    print('Both comparison directions and 530 nonzero reported shifts checked.')


if __name__ == '__main__':
    main()
