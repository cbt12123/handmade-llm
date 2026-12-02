"""Compile the portable LaTeX source; Python standard library only."""
from pathlib import Path
import shutil
import subprocess

root=Path(__file__).resolve().parent
executable=shutil.which('xelatex')
if not executable:
    raise SystemExit('XeLaTeX not found; install TeX Live and add its bin directory to PATH.')
build=root/'build'
build.mkdir(exist_ok=True)
for number in range(1,4):
    with (build/f'pass-{number}.log').open('w',encoding='utf-8') as log:
        result=subprocess.run([executable,'-interaction=nonstopmode','-halt-on-error',
                               '-output-directory='+build.as_posix(),'course-complete.tex'],
                              cwd=root,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(f'Compile failed; see {build / f"pass-{number}.log"}')
    print(f'Pass {number}/3 complete',flush=True)
shutil.copy2(build/'course-complete.pdf',root/'course-complete.pdf')
print(root/'course-complete.pdf')
