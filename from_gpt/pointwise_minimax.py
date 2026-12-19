"""Reproduce the three-line pointwise minimax calculation on the 1 mm lattice.

Run with Python 3, NumPy and Pillow. Coordinates and distances are in millimetres.
A complex number holds horizontal and vertical coordinates in its real and
imaginary parts. For the geometry calculations the target axes are rotated
back through the nominal 47.5 degrees, preserving all distances. This solver
is specific to the data below. It checks that the circles for the 12 endpoint
images cover the continuous angle interval and have admissible centres.
"""
from itertools import combinations
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).resolve().parent
HALF = np.deg2rad(2.5)
ROTATE = np.exp(1j * np.deg2rad(47.5))
CUT = 0.2 * np.sqrt(2)
POSITIVE = np.array([0.8+0.6j, 0.6-CUT+0.6j, 0.8+(0.8-CUT)*1j])
VERTICES = np.r_[POSITIVE, -POSITIVE]
TOL = 1e-10


def endpoints(source):
    """Return six images per extreme rotation for each source point."""
    base = source[:, None] + VERTICES
    return np.hstack((np.exp(-1j*HALF)*base, np.exp(1j*HALF)*base))


def enclosing_disks(images):
    """Return each centre, radius and support size using diameter or triangle tests."""
    count = images.shape[0]
    center = np.empty(count, complex)
    radius = np.empty(count)
    support = np.zeros(count, dtype=int)

    def accept(indices, candidate, lower, size):
        distances = np.abs(images[indices] - candidate[:, None])
        keep = distances.max(axis=1) <= lower + TOL
        selected = indices[keep]
        center[selected] = candidate[keep]
        radius[selected] = lower[keep]
        support[selected] = size

    for i, j in combinations(range(12), 2):
        free = np.flatnonzero(support == 0)
        u, v = images[free, i], images[free, j]
        accept(free, (u+v)/2, np.abs(u-v)/2, 2)

    for i, j, k in combinations(range(12), 3):
        free = np.flatnonzero(support == 0)
        if not free.size:
            break
        u = images[free, i]
        a = images[free, j] - u
        b = images[free, k] - u
        ab = a.conj()*b
        area2, dot = ab.imag, ab.real
        aa, bb = np.abs(a)**2, np.abs(b)**2
        # A triangle without obtuse angles contains its circumcentre.
        keep = ((np.abs(area2) > TOL) & (dot >= 0) &
                (aa >= dot) & (bb >= dot))
        offset = 0.5j * (a*bb - b*aa)[keep] / area2[keep]
        accept(free[keep], u[keep]+offset, np.abs(offset), 3)
    if not np.all(support):
        raise ArithmeticError("Some endpoint sets have no verified minimum disk.")
    return center, radius, support


def worst(source, center, images):
    """Maximize distance to centre over each full vertex arc, including its ends."""
    upper = np.abs(images - center[:, None]).max(axis=1)
    base = source[:, None] + VERTICES
    # An interior maximum needs a vertex pointing opposite the proposed centre.
    angle_to_opposite = np.angle(-base * center[:, None].conj())
    opposite = np.abs(angle_to_opposite) <= HALF + 1e-14
    peak = np.where(opposite, np.abs(base) + np.abs(center[:, None]), 0.0)
    return np.maximum(upper, peak.max(axis=1))


def solve(source):
    """Verify feasibility and the gap between lower and upper bounds at every site."""
    images = endpoints(source)
    center, radius, support = enclosing_disks(images)
    shift = center - source
    offsets = np.stack((np.abs(shift.imag), np.abs(shift.real),
                        np.abs(shift.imag-shift.real)/np.sqrt(2)), axis=1)
    if np.any(offsets > np.array([0.6, 0.8, 0.2]) + TOL):
        raise ArithmeticError("An endpoint centre needs a different feasible motor.")
    upper = worst(source, center, images)
    gap = np.abs(upper-radius).max()
    if gap > TOL:
        raise ArithmeticError("An interior arc exceeds the endpoint disk.")
    fixed = worst(source, source, images)
    print("Support sizes and counts", np.unique(support, return_counts=True))
    print("Maximum absolute bound gap in mm", gap)
    print("Largest offsets by line in mm", offsets.max(axis=0))
    print("Fixed, minimax, gain maxima in mm", fixed.max(), radius.max(),
          (fixed-radius).max())
    return center, radius, fixed, support


def draw_map(radius, gain):
    """Draw two labelled scientific plots from 121 by 121 rows in source order."""
    from PIL import Image, ImageDraw, ImageFont

    def font(size, bold=False):
        paths = ("/System/Library/Fonts/Supplemental/Arial" +
                 (" Bold" if bold else "") + ".ttf",
                 "DejaVuSans" + ("-Bold" if bold else "") + ".ttf",
                 "arialbd.ttf" if bold else "arial.ttf")
        for path in paths:
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
        return ImageFont.load_default(size=size)

    navy = "#153451"
    slate = "#405B70"
    page = Image.new("RGB", (1966, 1132), "white")
    pen = ImageDraw.Draw(page, "RGBA")
    top, step = 106, 7
    size = step*121
    palettes = [
        ["#11465c", "#197477", "#55a99c", "#b1dcd1", "#f6f3d8",
         "#ffcf85", "#ee9a56", "#c65b34", "#903022"],
        ["#f2f7f6", "#c2e3df", "#72c2bc", "#328f95", "#1c566e", "#19294e"]]

    def paint(values, lo, hi, colors):
        ramp = np.array([list(bytes.fromhex(c[1:])) for c in colors])
        levels = np.linspace(lo, hi, len(colors))
        rgb = np.stack([np.interp(values, levels, ch) for ch in ramp.T], axis=-1)
        return Image.fromarray(np.uint8(np.round(rgb)))

    for left, title, values, scale, ticks, colors in (
        (91, "Pointwise minimax bound (mm)", radius, (1, 5),
         ["1", "2", "3", "4", "5"], palettes[0]),
        (1044, "Reduction from the fixed motor (mm)", gain, (0, 0.020),
         ["0", "0.005", "0.010", "0.015", "0.020"], palettes[1])):
        pen.text((left+size/2, 42), title, font=font(39, True), anchor="mm", fill=navy)
        pixels = paint(values.reshape(121, 121)[::-1], *scale, colors)
        page.paste(pixels.resize((size, size), Image.Resampling.NEAREST), (left, top))
        for value in (-60, -30, 0, 30, 60):
            px = left+size//2+value*step
            py = top+size//2-value*step
            if abs(value) < 60:
                pen.line((px,top,px,top+size), fill=(255,255,255,135), width=2)
                pen.line((left,py,left+size,py), fill=(255,255,255,135), width=2)
            pen.text((px, top+size+29), str(value), font=font(31), anchor="mm", fill=slate)
            pen.text((left-14, py), str(value), font=font(31), anchor="rm", fill=slate)
        pen.rectangle((left, top, left+size, top+size), outline=navy, width=2)
        for x, y, name in ((40,30,"A"),(-40,30,"B"),(0,0,"Origin")):
            px, py = left+size//2+x*step, top+size//2-y*step
            pen.ellipse((px-11,py-11,px+11,py+11), fill=navy, outline="white", width=4)
            width = 26 if name != "Origin" else 62
            pen.rounded_rectangle((px-width,py-70,px+width,py-20), 6, fill=navy)
            pen.text((px,py-44),name,font=font(32,True),anchor="mm",fill="white")
        ramp = np.linspace(*scale, size)[None, :]
        page.paste(paint(ramp, *scale, colors).resize((size,36)), (left,1021))
        for i, label in enumerate(ticks):
            pen.text((left+i*size/4,1090), label, font=font(32), anchor="mm", fill=slate)
    page.save(OUTPUT/"pointwise-minimax-map.png")


def main():
    axis = np.arange(-60, 61)
    source = (axis[None, :] + 1j*axis[:, None]).ravel()
    center, radius, fixed, support = solve(source)
    translation = ROTATE*(center-source)
    predicted = ROTATE*center
    gain = np.maximum(fixed-radius, 0.0)
    draw_map(radius, gain)
    table = np.column_stack((source.real, source.imag, fixed, radius, gain,
                             predicted.real, predicted.imag, translation.real,
                             translation.imag, support))
    np.savetxt(OUTPUT/"pointwise-minimax.csv", table, delimiter=",", comments="",
               header="source_x_mm,source_y_mm,fixed_mm,minimax_mm,reduction_mm,"
                      "prediction_x_mm,prediction_y_mm,tx_at_47_5_deg_mm,"
                      "ty_at_47_5_deg_mm,support_size",
               fmt=["%d", "%d"] + ["%.10f"]*7 + ["%d"])
    targets = np.array([0j, 40+30j, -40+30j])
    idx = np.array([np.flatnonzero(source == p)[0] for p in targets])
    print("Origin, A and B rows")
    print(table[idx])
    print("Separation of the two optimal predictions in mm",
          abs(predicted[idx[1]]-predicted[idx[2]]))
    for s in (center-source)[idx]:
        print("Errors for one motor at the origin, A and B",
              worst(targets, targets+s, endpoints(targets)))


if __name__ == "__main__":
    main()
