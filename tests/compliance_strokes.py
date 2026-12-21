"""Run with python3 compliance_strokes.py /path/to/goodhart."""

import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


WHITE = (255, 255, 255)
RED = (255, 0, 0)
BLUE = (0, 0, 255)
SIDE = 32


def pdf(streams, size):
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {size} {size}] "
         "/Resources << >> /Contents [" +
         " ".join(f"{i+4} 0 R" for i in range(len(streams))) + "] >>").encode(),
    ]
    for stream in streams:
        data = stream.encode("ascii")
        objects.append(b"<< /Length %d >>\nstream\n" % len(data) + data + b"\nendstream")
    out = bytearray(b"%PDF-1.7\n")
    offsets = []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out.extend(b"%d 0 obj\n" % i + obj + b"\nendobj\n")
    xref = len(out)
    out.extend(b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1))
    for offset in offsets:
        out.extend(b"%010d 00000 n \n" % offset)
    out.extend(b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
               % (len(objects) + 1, xref))
    return out


def render(*streams, size=SIDE):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "input.pdf"
        src.write_bytes(pdf(streams, size))
        subprocess.run([BINARY, src, str(SIDE), Path(tmp) / "out", "1"],
                       check=True, timeout=15, stdout=subprocess.DEVNULL)
        header, dimensions, maximum, data = (Path(tmp) / "out_p1.ppm").read_bytes().split(b"\n", 3)
        if (header, dimensions, maximum, len(data)) != (b"P6", b"32 32", b"255", SIDE*SIDE*3):
            raise ValueError("unexpected PPM")
        return data


def pixel(data, x, y):
    start = 3*((SIDE-y-1)*SIDE+x)
    return tuple(data[start:start+3])


def circle(radius, offset=0):
    """Eight cubic arcs centered at (radius*4/3, radius*4/3)."""
    h = 4/3*math.tan(math.pi/16)
    center = radius*4/3

    def point(i, tangent=0, dx=0):
        c, s = math.cos(i*math.pi/4), math.sin(i*math.pi/4)
        return f"{center+radius*(c-tangent*s)+dx:.9f} {center+radius*(s+tangent*c):.9f}"

    path = point(0) + " m "
    for i in range(8):
        path += f"{point(i,h,offset if i == 0 else 0)} {point(i+1,-h)} {point(i+1)} c "
    return path + "W n "


class StrokeTests(unittest.TestCase):
    def test_clip_intersects_dot_with_center_outside(self):
        data = render("1 J 12 w 1 0 0 RG q 16 0 16 32 re W n /DeviceRGB CS 0 0 1 SCN",
                      "2 0 0 1 0 0 cm\n" + "7 16 m 7 16 l S\n"*600 +
                      "Q 6 6 m 6 6 l S")
        self.assertEqual(pixel(data, 17, 16), BLUE)
        self.assertEqual(pixel(data, 15, 16), WHITE)
        self.assertEqual(pixel(data, 6, 6), RED)

    def test_hairline_and_cap(self):
        data = render("1 J 0 w 5.5 5.5 m 5.5 5.5 l S 2 J 10 w 20 20 m 20 20 l S")
        self.assertLess(pixel(data, 5, 5)[0], 128)
        self.assertEqual(pixel(data, 20, 20), WHITE)

    def test_dot_dash_phase_reset_and_saved_state(self):
        def dots(x):
            return f"{x} 16 m {x} 16 l S\n"*300

        data = render("1 J 4 w 1 0 0 RG [3]4 d " + dots(4) + "q [1",
                      "2]0 d .5 G " + dots(10) + "Q " + dots(16) +
                      "[]0 d " + dots(22) + "0 G [0 3]0 d " + dots(28))
        self.assertEqual(pixel(data, 4, 16), WHITE)
        self.assertEqual(pixel(data, 10, 16), (128, 128, 128))
        self.assertEqual(pixel(data, 16, 16), WHITE)
        self.assertEqual(pixel(data, 22, 16), RED)
        self.assertEqual(pixel(data, 28, 16), (0, 0, 0))

    def test_short_dash_phase(self):
        lines = "".join(f"2.4995 {i}.5 m 2.5005 {i}.5 l S\n" for i in range(12))
        for phase, expected in (("0", BLUE), (".001", WHITE)):
            with self.subTest(phase=phase):
                data = render(f"0 0 1 RG 1 w [.001 .002] {phase} d\n" + lines)
                self.assertEqual(pixel(data, 2, 4), expected)

    def test_unresolved_dash_and_restored_color(self):
        lines = "".join(f"0 {i}.5 m 32 {i}.5 l S\n" for i in range(12))
        data = render("1 0 0 RG 1 w [.0001 .0003] 0 d q 0 0 1 SC [.0001] 0 d\n" +
                      lines + "Q 0 20.5 m 32 20.5 l S")
        self.assertEqual(pixel(data, 3, 4), (128, 128, 255))
        self.assertEqual(pixel(data, 3, 20), (255, 191, 191))

    def test_clip_after_dashed_lines_is_observed(self):
        lines = "".join(f"0 {i}.5 m 32 {i}.5 l S\n" for i in range(12))
        data = render("1 w [.0001 .0003] 0 d\n" + lines,
                      "10 16 10 16 re W n 1 0 0 rg 0 16 32 16 re f")
        self.assertEqual(pixel(data, 15, 24), RED)
        self.assertEqual(pixel(data, 5, 24), WHITE)

    def test_wide_strips_preserve_visible_overlap(self):
        lines = "10000000 w [.0001] 0 d 1 0 0 RG 0 -4999991 m 100000000 -4999991 l S\n"
        lines += "0 0 1 RG\n"
        for i in range(9):
            y = 5000000 + i*10000000
            lines += f"0 {y} m 100000000 {y} l S\n"
        data = render(lines)
        self.assertEqual(pixel(data, 4, 4), (128, 64, 191))
        self.assertEqual(pixel(data, 4, 16), (128, 128, 255))

    def test_triangles_must_not_accumulate_canceled_coverage(self):
        forward = "3 16.45 m 29 16.5 l 3 16.55 l h\n"
        reverse = "3 16.45 m 3 16.55 l 29 16.5 l h\n"
        for suffix, second in (("f*", forward), ("f", reverse), ("% no fill f", forward)):
            with self.subTest(suffix=suffix):
                data = render("1 0 0 rg\n" + forward*8500, second*8500 + suffix)
                self.assertTrue(all(c == 255 for c in data))

    def test_clip_color_and_partial_fill(self):
        clip = circle(12)
        run = (clip + "1 0 0 rg 0 0 32 32 re f\n")*1000
        for width in (32, 16):
            with self.subTest(width=width):
                data = render(run, clip + f"0 0 1 sc 0 0 {width} 32 re f")
                self.assertEqual(pixel(data, 12, 16), BLUE)
                self.assertEqual(pixel(data, 21, 16), BLUE if width == 32 else RED)
                self.assertEqual(pixel(data, 0, 0), WHITE)

    def test_magnified_control_point_is_not_a_circle(self):
        run = (circle(.012, -.0019) + "1 0 0 rg 0 0 .032 .032 re f\n")*1000
        # A saved graphics state forces the general path for comparison.
        expected = render("q\n" + run + "Q", size=".032")
        self.assertTrue(render(run, size=".032") == expected)


if __name__ == "__main__":
    BINARY = Path(sys.argv.pop(1)).resolve()
    unittest.main()
