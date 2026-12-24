"""Check the licenses in wheels and sdists: `python check_licenses.py FILE...`.

Each file must contain the licenses of daskr, equal to those of the version that
`subprojects/daskr.wrap` names. Its metadata must have the license expression of daskr.
"""

import configparser
import re
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
# file in the repository of daskr -> file in the wheel
FILES = {
    "LICENSE": "daskr/LICENSE",
    "original/LICENSE": "daskr/LICENSE-DASKR",
    "LICENSE-SPARSKIT": "daskr/LICENSE-SPARSKIT",
    "NOTICE.md": "daskr/NOTICE.md",
}


def read_archive(path: Path) -> dict[str, bytes]:
    """Return the files of a wheel or an sdist (without its top directory)."""
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as wheel:
            return {name: wheel.read(name) for name in wheel.namelist()}
    with tarfile.open(path) as sdist:
        return {
            member.name.split("/", 1)[1]: sdist.extractfile(member).read()  # type: ignore
            for member in sdist.getmembers()
            if member.isfile()
        }


def main(paths: list[Path]) -> None:
    """Check all files; stop at the first difference."""
    wrap = configparser.ConfigParser()
    wrap.read(ROOT / "subprojects" / "daskr.wrap")
    url, revision = wrap["wrap-git"]["url"], wrap["wrap-git"]["revision"]
    with tempfile.TemporaryDirectory() as tmp:
        clone = [
            "git",
            "-c",
            "core.autocrlf=false",
            "-c",
            "advice.detachedHead=false",
            "clone",
            "-q",
            "--depth",
            "1",
        ]
        subprocess.run([*clone, "--branch", revision, url, tmp], check=True)
        expected = {name: (Path(tmp) / name).read_bytes() for name in FILES}
        meson = (Path(tmp) / "meson.build").read_text(encoding="utf-8")
    match = re.search(r"^  license: '(.*)',$", meson, re.MULTILINE)
    assert match is not None
    expression = f"License-Expression: {match[1]}"
    assert paths, "no files to check"
    for path in paths:
        files = read_archive(path)
        is_wheel = path.suffix == ".whl"
        for source, installed in FILES.items():
            name = installed if is_wheel else f"subprojects/daskr/{source}"
            # git can change the ends of lines on Windows
            assert files[name].replace(b"\r\n", b"\n") == expected[source], name
        metadata = next(
            text.decode()
            for name, text in files.items()
            if name.endswith(".dist-info/METADATA") or name == "PKG-INFO"
        )
        assert expression in metadata.splitlines(), expression
        print(f"{path.name}: licenses of daskr {revision}, {expression}: OK")
        libraries = [n for n in files if re.search(r"\.(dll|dylib|so)[.\d]*$", n)]
        print(f"  libraries: {', '.join(libraries) or 'none'}")


if __name__ == "__main__":
    main([Path(arg) for arg in sys.argv[1:]])
