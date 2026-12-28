#!/usr/bin/env python3
"""Puts together the SD card ZIP. Called by build.sh.

    make_zip.py --find-apk <apk or folder>     prints the APK to use
    make_zip.py <apk> <wrapper> <output zip>
    make_zip.py - <wrapper> <output zip>         without the game (for CI)

With an APK, the ZIP holds it and the icon taken from it: personal use only,
never publish it.
"""
import sys
import time
import zipfile
from pathlib import Path

SD = Path(__file__).resolve().parent.parent / "sd"
GAME = "Roms/PORTS/Games/HillClimbRacing"
ICON = "Roms/PORTS/Imgs/Hill Climb Racing.png"  # Onion pairs it with the .port by name

LIBRARY = "lib/armeabi-v7a/libgame.so"
APK_ICON = "res/drawable-hdpi-v4/icon.png"
LIBRARY_SIZE = 4572064  # tells 1.48.1 from the other versions
NEEDED = {APK_ICON, "assets/stages/bog/bogland-day-sky_HD.png", "assets/audio/bgmusic00.ogg"}


def problem(path):
    """Why this APK cannot be used, or None."""
    try:
        with zipfile.ZipFile(path) as apk:
            names = set(apk.namelist())
            if LIBRARY not in names:
                return "not Hill Climb Racing for ARMv7"
            if apk.getinfo(LIBRARY).file_size != LIBRARY_SIZE or not NEEDED <= names:
                return "another version, use 1.48.1"
    except (OSError, zipfile.BadZipFile):
        return "not a readable APK"
    return None


def find_apk(where):
    where = Path(where)
    if where.is_dir():
        found = sorted(p for p in where.iterdir() if p.suffix.lower() == ".apk")
    else:
        found = [where]
    if not found:
        sys.exit("Error: copy the Hill Climb Racing 1.48.1 APK next to build.sh (any name will do)")
    reasons = {p: problem(p) for p in found}
    for path, reason in reasons.items():
        if reason is None:
            return path
    sys.exit("Error: no usable APK\n" + "\n".join(f"  {p}: {r}" for p, r in reasons.items()))


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--find-apk":
        print(find_apk(sys.argv[2]))
        return
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    wrapper, out = map(Path, sys.argv[2:])
    apk_path = None if sys.argv[1] == "-" else Path(sys.argv[1])

    with zipfile.ZipFile(out, "w") as zf:
        def add(name, data, executable=False, compress=zipfile.ZIP_DEFLATED):
            info = zipfile.ZipInfo(name, time.localtime()[:6])
            info.compress_type = compress
            info.create_system = 3  # Unix, for the permissions
            info.external_attr = (0o100755 if executable else 0o100644) << 16
            zf.writestr(info, data)

        for path in sorted(p for p in SD.rglob("*") if p.is_file()):
            data = path.read_bytes().replace(b"\r\n", b"\n")  # the console's shell needs LF
            add(path.relative_to(SD).as_posix(), data, executable=True)
        add(f"{GAME}/hillclimb_wrapper", wrapper.read_bytes(), executable=True)
        if apk_path:
            with zipfile.ZipFile(apk_path) as apk:
                add(ICON, apk.read(APK_ICON))
            add(f"{GAME}/hill_climb_racing_1.48.1.apk", apk_path.read_bytes(), compress=zipfile.ZIP_STORED)


if __name__ == "__main__":
    main()
