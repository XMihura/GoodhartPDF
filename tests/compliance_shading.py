"""Rendering invariants for soft masks, single shadings and the fallback.

Run using python3 compliance_shading.py /path/to/goodhart.
"""
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from compliance_layers import pdf, stream


def draw(document):
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "input.pdf"
        src.write_bytes(document)
        subprocess.run([binary, src, "500", Path(tmp) / "render", "1"],
                       check=True, stdout=subprocess.PIPE, timeout=15)
        data = (Path(tmp) / "render_p1.ppm").read_bytes().split(b"\n", 3)
        assert data[:3] == [b"P6", b"500 500", b"255"] and len(data[3]) == 750000
        return data[3]


def pixel(data, x, y):
    offset = 3*(500*y+x)
    return tuple(data[offset:offset+3])


class ShadingTests(unittest.TestCase):
    def test_radial_domain(self):
        # This pair represents the same mask via the shading domain or
        # exponential function endpoint. 0.25 ** 1.5 == 0.125.
        cases = Path(__file__).with_name("masks")
        base, narrow, equivalent = (draw((cases / (name+".pdf")).read_bytes())
                                    for name in ("base", "narrow", "equivalent"))
        self.assertNotEqual(base, narrow)
        self.assertEqual(narrow, equivalent)

    def test_function_box_and_clip_restore(self):
        fn = stream("/FunctionType 4 /Domain [0 1 0 1] /Range [0 1 0 1 0 1]",
                    b"{ pop pop 1 0 0 }")
        sh = b"""<< /ShadingType 1 /ColorSpace /DeviceRGB /Matrix [64 0 0 64 0 0]
                /BBox [8 8 40 40] /Function 6 0 R >>"""
        res = "/Shading << /Paint 5 0 R >>"
        for extra in ("", " 0 0 1 rg 48 24 16 16 re f"):
            data = draw(pdf(res, "/Paint sh"+extra, [sh,fn]))
            self.assertEqual(pixel(data, 200, 250), (255,0,0))
            self.assertEqual(pixel(data, 25, 250), (255,255,255))
            self.assertEqual(pixel(data, 430, 250), (0,0,255) if extra else (255,255,255))

    def test_saved_stroke_caps(self):
        # Use a graphics state resource and grayscale paint to exercise the
        # general renderer with round, butt, then projecting square caps.
        res = "/ExtGState << /Pen << /LC 1 /LW 8 >> >>"
        ops = ("0 G 8 w q /Pen gs 8 32 m 8 32 l S Q 20 32 m 20 32 l S "
               "2 J 32 32 m 42 32 l S 56 32 m 56 32 l S")
        data = draw(pdf(res, ops, []))
        for x,expected in [(8,0),(20,255),(29,0),(45,0),(56,255)]:
            self.assertEqual(pixel(data, int(x*500/64), 250), (expected,)*3)


if __name__ == "__main__":
    binary = Path(sys.argv.pop(1)).resolve()
    unittest.main()
