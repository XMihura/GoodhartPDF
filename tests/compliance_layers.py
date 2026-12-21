"""Run with python3 compliance_layers.py /path/to/goodhart. No PDF libraries needed."""
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path


def stream(attrs, data):
    raw = zlib.compress(data)
    return (f"<< {attrs} /Filter /FlateDecode /Length {len(raw)} >>\nstream\n".encode()
            + raw + b"\nendstream")


def pdf(resources, content, objects, page=""):
    parts = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Count 1 /Kids [3 0 R] >>",
        (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 64 64] /Contents 4 0 R "
         f"/Resources << {resources} >> {page} >>").encode(),
        stream("", content.encode()),
        *objects,
    ]
    buf = bytearray(b"%PDF-1.7\n")
    xref = [b"0000000000 65535 f \n"]
    for number, obj in enumerate(parts, 1):
        xref.append(f"{len(buf):010} 00000 n \n".encode())
        buf.extend(f"{number} 0 obj\n".encode() + obj + b"\nendobj\n")
    start = len(buf)
    buf.extend(f"xref\n0 {len(xref)}\n".encode() + b"".join(xref))
    buf.extend(f"trailer << /Size {len(xref)} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode())
    return buf


RED, GREEN, BLUE, WHITE = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)
GROUP = "/Group << /S /Transparency /CS /DeviceRGB >>"


def mesh(color, extra="", extent="64"):
    data = b"".join(struct.pack(">HHBBB", round(x*65535/99), round(y*65535/99), *color)
                    for y in range(100) for x in range(100))
    return stream("/ShadingType 5 /ColorSpace /DeviceRGB /VerticesPerRow 100 "
                  "/BitsPerCoordinate 16 /BitsPerComponent 8 "
                  f"/Decode [0 {extent} 0 {extent} 0 1 0 1 0 1] {extra}", data)


class Layers(unittest.TestCase):
    def draw(self, *args):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.pdf"
            path.write_bytes(pdf(*args))
            subprocess.run([binary, path, "64", Path(tmp) / "result", "1"],
                           check=True, timeout=15, stdout=subprocess.PIPE)
            magic, dimensions, maximum, data = (Path(tmp) / "result_p1.ppm").read_bytes().split(b"\n", 3)
        self.assertEqual((magic, dimensions, maximum, len(data)), (b"P6", b"64 64", b"255", 64*64*3))
        return lambda x, y: tuple(data[3*(64*y+x):3*(64*y+x+1)])

    def test_image_sampling_and_color(self):
        # Each 3x3 source block has one black center and eight white neighbors.
        samples = bytes(0 if x % 3 == y % 3 == 1 else 255
                        for y in range(96) for x in range(96) for _ in range(3))
        for mode, expected in [("", RED), ("/Interpolate false", RED),
                               ("/Interpolate true", (28, 227, 227))]:
            with self.subTest(mode=mode):
                image = stream("/Type /XObject /Subtype /Image /Width 96 /Height 96 "
                               "/ColorSpace /DeviceRGB /BitsPerComponent 8 /Decode [1 0 0 1 0 1] "
                               + mode, samples)
                pixel = self.draw("/XObject << /Img 5 0 R >>",
                                  "0 1 0 rg 0 0 64 64 re f q 0 32 -32 0 48 16 cm /I#6dg Do Q "
                                  "0 0 1 rg 24 24 8 8 re f", [image])
                self.assertEqual(pixel(19, 19), expected)
                self.assertEqual(pixel(2, 2), GREEN)
                self.assertEqual(pixel(28, 36), BLUE)

    def test_compound_pattern_hole(self):
        tile = stream("/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 2 "
                      "/BBox [0 0 64 64] /XStep 64 /YStep 64 /Resources << >>",
                      b"1 0 0 rg 0 0 64 64 re 16 16 32 32 re f* 0 G 2 w 1 1 62 62 re S")
        pixel = self.draw("/Pattern << /T 5 0 R >>",
                          "0 1 0 rg 0 0 64 64 re f /Pattern cs /T scn 0 0 64 64 re f", [tile])
        self.assertEqual(pixel(7, 7), RED)
        self.assertEqual(pixel(28, 28), GREEN)

    def test_rotated_image_rows(self):
        image = stream("/Subtype /Image /Width 2 /Height 2 /ColorSpace /DeviceRGB "
                       "/BitsPerComponent 8", bytes(RED + GREEN + BLUE + WHITE))
        pixel = self.draw("/XObject << /I 5 0 R >>", "0 64 -64 0 64 0 cm /I Do", [image])
        self.assertEqual([pixel(x, y) for y in (8, 56) for x in (8, 56)],
                         [GREEN, WHITE, RED, BLUE])

    def test_occluded_pattern_average(self):
        attrs = ("/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 2 "
                 "/BBox [0 0 8 8] /XStep 8 /YStep 8 /Matrix [.125 0 0 .125 0 0] ")
        parent = stream(attrs + "/Resources << /Pattern << /A 6 0 R /B 7 0 R >> >>",
                        b"/Pattern cs /A scn 0 0 4 8 re f /B scn 4 0 4 8 re f "
                        b"0 1 0 rg 1 1 3 6 re f 0 G 1 w .5 .5 7 7 re S")
        children = [stream(attrs + "/Resources << >>",
                           f"{c} rg 0 0 8 8 re f 2 2 4 4 re f {c} RG 1 w .5 .5 7 7 re S".encode())
                    for c in ("1 0 0", "0 0 1")]
        pixel = self.draw("/Pattern << /T 5 0 R >>", "/Pattern cs /T scn 0 0 64 64 re f",
                          [parent, *children])
        # The left child is completely obscured. Green and blue each
        # occupy 18/64 of the cell, with a black frame covering the rest.
        self.assertEqual(pixel(20, 20), (0, 72, 72))

    def test_anisotropic_pattern(self):
        tile = stream("/Type /Pattern /PatternType 1 /PaintType 1 /TilingType 2 "
                      "/BBox [0 0 64 64] /XStep 64 /YStep 64 /Matrix [.025 0 0 1 0 0] "
                      "/Resources << >>",
                      b"1 0 0 rg 0 0 64 64 re f 0 1 0 rg 2 16 60 32 re f 0 G 2 w 1 1 62 62 re S")
        pixel = self.draw("/Pattern << /T 5 0 R >>", "/Pattern cs /T scn 0 0 64 64 re f", [tile])
        self.assertEqual(pixel(0, 0), (0, 0, 0))
        self.assertEqual(pixel(0, 8), RED)
        self.assertEqual(pixel(0, 32), GREEN)

    def test_lattice_uses_ctm(self):
        pixel = self.draw("/Shading << /A 5 0 R >>", ".5 0 0 1 32 0 cm /A sh",
                          [mesh(BLUE, "/Matrix [1 0 0 1 128 0]")])
        self.assertEqual(pixel(12, 20), WHITE)
        self.assertEqual(pixel(42, 20), BLUE)

    def test_group_blend(self):
        pixel = self.draw("/Shading << /A 5 0 R /B 6 0 R >> "
                          "/ExtGState << /Half << /ca .5 >> /Blend << /BM /Screen >> >>",
                          "q /Half gs .5 0 0 1 0 0 cm /A sh Q /Blend gs /B sh",
                          [mesh(RED), mesh(BLUE)], GROUP)
        self.assertIn(pixel(12, 20), [(127, 0, 255), (128, 0, 255)])
        self.assertEqual(pixel(45, 20), BLUE)

    def test_scaled_luminosity_mask_clip(self):
        # Half a page in the mask's user space is much less than 1e-6.
        form = stream("/Type /XObject /Subtype /Form /BBox [0 0 .00000032 .00000064] "
                      "/Matrix [100000000 0 0 100000000 0 0] "
                      "/Resources << /Shading << /Ink 5 0 R >> >> " + GROUP, b"/Ink sh")
        pixel = self.draw("/Shading << /A 5 0 R /B 6 0 R >> "
                          "/ExtGState << /Clip << /SMask << /S /Luminosity /G 7 0 R >> >> >>",
                          "q 100000000 0 0 100000000 0 0 cm /A sh Q /Clip gs /B sh",
                          [mesh(WHITE, extent=".00000064"), mesh(RED), form], GROUP)
        self.assertEqual(pixel(12, 20), RED)
        self.assertEqual(pixel(45, 20), WHITE)


if __name__ == "__main__":
    binary = Path(sys.argv.pop(1)).resolve()
    unittest.main()
