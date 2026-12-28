#!/usr/bin/env bash
# Builds dist/HillClimbRacing-MiyooMini.zip, to be extracted at the root of the SD card.
#
#   ./build.sh [game.apk]      (default: the APK in this folder)
#   ./build.sh --no-apk        package without the game, as GitHub Actions does
#
# Runs on Linux x86_64 or WSL and needs only bash, curl, tar, xz and python3.
# The compiler is downloaded to a temporary folder that is
# deleted at the end, also on errors and Ctrl+C.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

TOOLCHAIN_URL=https://github.com/shauninman/miyoomini-toolchain-buildroot/releases/download/v0.0.3/miyoomini-toolchain.tar.xz
TOOLCHAIN_SHA=e158b6ebde0c933ecd57b36760fb8602fad4176a09fb61559dc7bcffe6624f2e
OUT=dist/HillClimbRacing-MiyooMini.zip

die() { echo "Error: $*" >&2; exit 1; }

[ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || die "run this on Linux x86_64 or in WSL"
for tool in curl tar xz python3 sha256sum; do
    command -v "$tool" >/dev/null || die "$tool is missing (Ubuntu/Debian: sudo apt install curl tar xz-utils python3)"
done
python3 -c 'import sys; sys.exit(sys.version_info < (3, 8))' || die "python3 3.8 or newer is needed"

# Before the long download: is the game there, and is it the right version?
export PYTHONDONTWRITEBYTECODE=1
if [ "${1:-}" = --no-apk ]; then
    APK=-
    OUT=dist/HillClimbRacing-MiyooMini-noAPK.zip
    echo "Game: not included"
else
    APK=$(python3 tools/make_zip.py --find-apk "${1:-.}")
    echo "Game: $APK"
fi

TMP=$(mktemp -d "${TMPDIR:-/tmp}/hcr-build.XXXXXX")
trap 'rm -rf "$TMP"' EXIT
trap 'exit 130' INT TERM
[ "$(df -Pk "$TMP" | awk 'NR==2 {print $4}')" -gt 2200000 ] || die "2.2 GB free are needed in $TMP"

fetch() { # url sha256 file
    curl -fL --retry 3 --progress-bar -o "$3" "$1" || die "download failed: $1"
    echo "$2  $3" | sha256sum -c --quiet || die "unexpected content: $1"
}
echo "Downloading the compiler (280 MB)..."
fetch "$TOOLCHAIN_URL" "$TOOLCHAIN_SHA" "$TMP/toolchain.tar.xz"
echo "Unpacking the compiler..."
tar xJf "$TMP/toolchain.tar.xz" -C "$TMP"
rm "$TMP/toolchain.tar.xz"

echo "Compiling..."
CROSS=$TMP/miyoomini-toolchain/bin/arm-linux-gnueabihf
CFLAGS=(-std=gnu11 -O3 -march=armv7-a -mtune=cortex-a7 -mfpu=neon-vfpv4 -mfloat-abi=hard
        -fomit-frame-pointer -DPLATFORM_MIYOO -D_GNU_SOURCE -Wall -Wextra -Isrc)
objects=() jobs=()
while IFS= read -r source; do
    object=$TMP/${source//\//_}.o
    "$CROSS-gcc" "${CFLAGS[@]}" -c "$source" -o "$object" &
    jobs+=($!)
    objects+=("$object")
done < <(find src -name '*.c' | LC_ALL=C sort)
for job in "${jobs[@]}"; do wait "$job" || die "compilation failed"; done
"$CROSS-gcc" "${CFLAGS[@]}" "${objects[@]}" -o "$TMP/wrapper" -lz -lm -ldl -lpthread
"$CROSS-strip" --strip-all "$TMP/wrapper"

echo "Creating the ZIP..."
mkdir -p dist
python3 tools/make_zip.py "$APK" "$TMP/wrapper" "$TMP/out.zip"
mv "$TMP/out.zip" "$OUT"

echo
echo "Done: $PWD/$OUT ($(du -h "$OUT" | cut -f1))"
echo "Extract it at the root of the SD card."
if [ "$APK" = - ]; then
    echo "Then copy your 1.48.1 APK into Roms/PORTS/Games/HillClimbRacing."
else
    echo "It contains the game: do not share it."
fi
