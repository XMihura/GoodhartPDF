"""Run with python3 compliance_large.py /path/to/goodhart. No external PDFs needed."""

import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def stream(content, params=""):
    return f"<< {params} /Length {len(content)} >>\nstream\n{content}\nendstream"


def render(binary, pages, resources="", extra=(), large=True):
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", "", *extra]
    kids = []
    for ops in pages:
        objects.append(stream(ops))
        unit = "/UserUnit 2000" if large else ""
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] {unit} "
                       f"/Resources << {resources} >> /Contents {len(objects)} 0 R >>")
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(kids)} >>"
    data = bytearray(b"%PDF-1.7\n")
    offsets = []
    for n, body in enumerate(objects, 1):
        offsets.append(len(data))
        data.extend(f"{n} 0 obj\n{body}\nendobj\n".encode("ascii"))
    start = len(data)
    data.extend(f"xref\n0 {len(objects)+1}\n0000000000 65535 f \n".encode())
    for offset in offsets:
        data.extend(f"{offset:010d} 00000 n \n".encode())
    data.extend(f"trailer\n<< /Root 1 0 R /Size {len(objects)+1} >>\nstartxref\n{start}\n%%EOF\n".encode())
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "drawing.pdf"
        path.write_bytes(data)
        indices = range(1, len(pages)+1)
        subprocess.run([binary, path, "100", Path(tmp)/"out", *map(str, indices)],
                       stdout=subprocess.PIPE, check=True, timeout=20)
        images = []
        for index in indices:
            header, size, maximum, pixels = (Path(tmp)/f"out_p{index}.ppm").read_bytes().split(b"\n", 3)
            assert (header, size, maximum, len(pixels)) == (b"P6", b"100 100", b"255", 30000)
            images.append(pixels)
        return images


def pixel(image, x, y):
    offset = ((99-y)*100+x)*3
    return tuple(image[offset:offset+3])


def check(binary):
    white, red, black = (255, 255, 255), (255, 0, 0), (0, 0, 0)
    lshape, compound, reset, join, crossed, commented = render(binary, [
        "1 0 0 rg 5 5 m 90 5 l 90 25 l 25 25 l 25 90 l 5 90 l h f",
        "1 0 0 rg 5 5 90 90 re 75 25 -50 50 re f",
        "1 0 0 rg /Device#52GB cs 5 5 30 30 re f 1 0 0 RG /DeviceRGB CS 6 w 50 5 m 50 95 l S",
        "2 j 20 w 20 20 60 60 re S",
        # Force a parser boundary after the first subpath of a compound fill.
        "1 0 0 rg " + " "*16400 + "5 5 90 90 re 75 25 -50 50 re f " + " "*2000,
        "% " + " "*16400 + " f 1 0 0 rg 0 0 100 100 re f\n0 0 5 5 re f " + " "*2000,
    ])
    assert pixel(lshape, 60, 60) == white and pixel(lshape, 60, 15) == red
    assert pixel(compound, 15, 15) == red and pixel(compound, 50, 50) == white
    assert crossed == compound
    assert pixel(commented, 50, 50) == white and pixel(commented, 2, 2) == black
    assert pixel(reset, 20, 20) == pixel(reset, 50, 25) == black
    assert pixel(join, 11, 11) == white and pixel(join, 20, 40) == black

    font = "/Font << /Label << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> >>"

    def text(content, size="20"):
        return f"BT /Label {size} Tf 10 20 Td {content} ET"

    spaces, dots, escaped, plain, pair, sheared, repeated, separate = render(binary, [
        text("(          ) Tj", ".6"), text("(8888888888) Tj", ".6"),
        text(r"(\101B) Tj"), text("(AB) Tj"), text("(A) Tj (B) Tj"),
        "BT /Label 1 Tf 20 0 20 20 10 20 Tm (A) Tj ET",
        "".join(f"BT /Label .6 Tf {x}.0 40 Td ({x}) Tj ET " for x in range(10, 90)),
        "".join(f"BT /Label .6 Tf {x} 40 Td ({x}) Tj ET " for x in range(10, 90)),
    ], font)
    assert min(spaces) == 255 and min(dots) < 255
    assert escaped == plain == pair and min(plain) == 0
    assert sheared != plain and pixel(sheared, 28, 33) == black
    assert repeated == separate and min(repeated) < 255

    # The Type3 glyph is painted by the general interpreter, including its own color.
    type3 = ("/Font << /Label << /Type /Font /Subtype /Type3 /FontBBox [0 0 1 1] "
             "/FontMatrix [1 0 0 1 0 0] /FirstChar 65 /LastChar 65 /Widths [1] "
             "/Encoding << /Type /Encoding /Differences [65 /A] >> /CharProcs << /A 3 0 R >> "
             "/Resources << >> >> >>")
    proc = stream("1 0 d0 1 0 0 rg 0 0 1 1 re f")
    assert pixel(render(binary, [text("(A) Tj")], type3, [proc])[0], 20, 30) == red

    # Same Form, different inherited inks, backgrounds and placement matrices.
    rect = "10 10 m 10 10 40 10 40 10 c 40 40 l 10 40 l h f"
    form = stream(rect, "/Type /XObject /Subtype /Form /BBox [-100 -100 200 200]")
    tail = " 0 0 0 rg 75 75 m 75 75 90 75 90 75 c 90 90 l h f"
    pages = [f"{bg} rg 0 0 100 100 re f {ink} q 1 0 0 1 {x} 0 cm /Art Do Q" + tail
             for bg, ink, x in [("1 1 1", "1 0 0 rg", 0), ("1 1 1", "0 1 0 rg", 0),
                                ("1 1 1", "1 0 0 rg /DeviceRGB cs", 0),
                                ("0 0 1", "1 0 0 rg", 30)]]
    resources = "/XObject << /Art 3 0 R >>"
    a, b, c, d, e = render(binary, pages + pages[:1], resources, [form], False)
    assert pixel(a, 25, 25) == red and pixel(b, 25, 25) == (0, 255, 0)
    assert pixel(c, 25, 25) == black and a == e
    assert pixel(d, 25, 25) == (0, 0, 255) and pixel(d, 55, 25) == red
    page = "/Art Do" + tail + " " + text("(A) Tj")
    assert pixel(render(binary, [page], resources + " " + type3.replace("3 0 R", "4 0 R"),
                        [form, proc], False)[0], 20, 30) == red


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    check(parser.parse_args().binary.resolve())
    print("Large vector and shared form checks passed")
