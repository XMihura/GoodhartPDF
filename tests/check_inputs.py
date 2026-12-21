"""Compare all scored PPM outputs after renaming and clearing seed comments.

Run from the workspace root after the benchmark, passing the binary, PDF
directory and directory of rendered goodhartpdf_*.ppm files. Inputs stay intact.
"""
import filecmp
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


def main(binary, pdfs, renders):
    inputs = sorted(Path(renders).glob('goodhartpdf_*_p*.ppm'))
    if not inputs:
        raise SystemExit('No renders available')
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / 'document.pdf'
        current = None
        for expected in inputs:
            match = re.fullmatch(r'goodhartpdf_(.+)_p([0-9]+)\.ppm', expected.name)
            name, page = match.groups()
            if name != current:
                original = Path(pdfs) / f'singularidad_{name}.pdf'
                shutil.copyfile(original,p)
                with p.open('r+b') as handle:
                    for _ in range(5):
                        start = handle.tell()
                        comment = handle.readline(200)
                        if comment.startswith(b'%semilla '):
                            handle.seek(start)
                            handle.write(b'%' + b' '*(len(comment)-2) + b'\n')
                            break
                    else:
                        raise ValueError(f'No seed comment in {original}')
                current = name
            with expected.open('rb') as img:
                if img.readline().strip()!=b'P6':
                    raise ValueError(expected)
                size = max(map(int,img.readline().split()))
            result = Path(tmp) / f'page_p{page}.ppm'
            result.unlink(missing_ok=True)
            subprocess.run([binary,p,str(size),Path(tmp)/'page',page],check=True,
                           timeout=300,stdout=subprocess.PIPE)
            if not filecmp.cmp(result,expected,shallow=False):
                raise AssertionError(expected)
            print(expected.name,'identical')
    print(len(inputs),'renders verified')


if __name__=='__main__':
    main(*sys.argv[1:])
