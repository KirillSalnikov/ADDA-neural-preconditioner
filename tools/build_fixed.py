"""Create an isolated source tree with the reference FFTW_ESTIMATE plans."""

from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    src = root / "vendor/adda/src"
    fixed = root / "build/fixed/src"
    for file in sorted(src.rglob("*")):
        if not file.is_file() or file.is_symlink():
            continue
        if file.name not in ("Makefile", "common.mk") and file.suffix not in (
            ".c",
            ".h",
            ".inc",
            ".f",
            ".f90",
            ".cl",
        ):
            continue
        if file.name == "githash.h":
            continue
        target = fixed / file.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        data = file.read_bytes()
        if file.name in ("fft.c", "precond.c"):
            if b"FFTW_MEASURE" not in data:
                raise RuntimeError(f"review FFTW planning settings in {file.name}")
            data = data.replace(b"FFTW_MEASURE", b"FFTW_ESTIMATE")
        if not target.is_file() or target.read_bytes() != data:
            target.write_bytes(data)


if __name__ == "__main__":
    main()
