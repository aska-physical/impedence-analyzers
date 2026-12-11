"""Execute single-edit source mutants in throwaway copies, never in the checkout."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]

PYTHON = [
    ("(base - top)", "(top - base)"),
    ("2*h/a, 2*h_max/a", "h/a, h_max/a"),
    ("n * thick", "n * thin"),
    ("min(lo, x), max(hi, y)", "max(lo, x), min(hi, y)"),
    ("range(1, subdivisions)", "range(1, subdivisions - 1)"),
    ("den + y*y", "den + 2*y*y"),
    ("(images + 1) * thin", "(images + 2) * thin"),
    ("hi = next_upper if", "hi = 0 if"),
    ("(b - p)", "(b + p)"),
    ("lo, hi = hi, lo", "lo, hi = lo, hi"),
    ("p if n else 2 * p", "p if n else p"),
    ("scale) - 1)", "scale) - 0)"),
    ("n * thin, scale) + 1", "n * thin, scale) + 0"),
    ("upper - (-weight * hi // b)", "upper + weight * hi // b"),
    ("16*a - 4*d", "16*a + 4*d"),
    ("PI[0] * scale / hi", "PI[0] * scale / lo"),
    ("top / k[1]", "base / k[1]"),
    ("homogeneous + 1", "homogeneous - 1"),
    ("low <= a and b <= high", "low <= a or b <= high"),
    ("b < low or high < a", "b <= low or high <= a"),
    ("if not 0 < lo <= hi", "if not lo <= hi"),
    ("type(x) not in (int, Q)", "not isinstance(x, (int, Q))"),
]
C = [
    ("z = 2 * n * h", "z = n * h"),
    ("den + a * a", "den + a * a * 2"),
    ("p < 0 ? u :", "p < 0 ? 0 :"),
    ("2 * p : p", "p : p"),
    ("p < 0 ? r : l", "p < 0 ? l : r"),
    ("x / y - (x % y < 0)", "x / y"),
    ("x / y + (x % y > 0)", "x / y"),
    ("h_min > h_max", "h_min >= h_max"),
]


def exercise(work, source, test, changes):
    path = work / source
    original = path.read_text(encoding="utf-8")
    flags = ["-I", "-B"]
    if sys.flags.optimize:
        flags.append("-O")
    if "error" in sys.warnoptions:
        flags.extend(["-W", "error"])
    for old, new in [("", ""), *changes]:
        if old and original.count(old) != 1:
            raise RuntimeError(f"edit site moved in {source}, {old!r}")
        path.write_text(original.replace(old, new, 1), encoding="utf-8")
        run = subprocess.run([sys.executable, *flags, test, *(["-f"] if source.endswith(".c") else [])], cwd=work, text=True,
                             capture_output=True, timeout=45)
        if not old:
            run.check_returncode()
        elif run.returncode != 1 or "FAIL:" not in run.stderr or "AssertionError" not in run.stderr:
            raise RuntimeError(f"survivor or harness error in {source}, {old!r}\n{run.stderr}")
    path.write_text(original, encoding="utf-8")
    print(f"{source} killed {len(changes)}/{len(changes)}")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for path in ("kelvin.py", "tests/test_kelvin.py", "tests/kelvin_oracle.py",
                     "tests/test_kelvin_c.py", "studies/kelvin/kelvin.c", "studies/kelvin/kelvin.h"):
            (work / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / path, work / path)
        exercise(work, "kelvin.py", "tests/test_kelvin.py", PYTHON)
        exercise(work, "studies/kelvin/kelvin.c", "tests/test_kelvin_c.py", C)


if __name__ == "__main__":
    main()
