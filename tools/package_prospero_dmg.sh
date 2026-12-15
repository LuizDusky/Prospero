#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
core=${1:?Usage: package_prospero_dmg.sh /path/to/kyty_emulator output-directory version}
out=${2:?Provide output directory}
version=${3:?Provide numeric version X.Y.Z}
[[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
[[ $(uname -m) == arm64 ]]
test -x "$core"
core=$(cd "$(dirname "$core")" && pwd)/$(basename "$core")
mkdir -p "$out"
out=$(cd "$out" && pwd)
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
mkdir "$scratch/stage"
PROSPERO_VERSION="$version" bash "$root/tools/build_prospero_launcher.sh" "$scratch/stage"
app="$scratch/stage/Prospero.app"
install -m 755 "$core" "$app/Contents/MacOS/kyty_emulator"
lipo -verify_arch arm64 "$app/Contents/MacOS/kyty_emulator"
# Reject any undeployed dynamic dependency instead of silently shipping a broken bundle.
if otool -L "$core" | tail -n +2 | awk '{print $1}' | grep -Ev '^(/usr/lib/|/System/Library/)' ; then
    echo "Non-system core dependencies need explicit packaging." >&2; exit 1
fi
minimum=$(xcrun vtool -show-build "$core" | awk '/minos / {print $2; exit}')
[[ "$minimum" =~ ^[0-9]+(\.[0-9]+){1,2}$ ]]
/usr/libexec/PlistBuddy -c "Set :LSMinimumSystemVersion $minimum" "$app/Contents/Info.plist"
mkdir -p "$app/Contents/Resources/Licenses"
cp "$root/LICENSE" "$app/Contents/Resources/Licenses/Prospero.txt"
cp -R "$root/LICENSES/." "$app/Contents/Resources/Licenses/"
if [[ -f "${KYTY_FEX_DIR:-$(dirname "$root")/fexcore}/LICENSE" ]]; then
    cp "${KYTY_FEX_DIR:-$(dirname "$root")/fexcore}/LICENSE" "$app/Contents/Resources/Licenses/FEXCore.txt"
fi
# Preserve JIT entitlements when signing the nested executable.
codesign --force --sign - --options runtime --entitlements "$root/src/macos_jit.entitlements" "$app/Contents/MacOS/kyty_emulator"
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
plutil -lint "$app/Contents/Info.plist"
ln -s /Applications "$scratch/stage/Applications"
dmg="$out/Prospero-v$version-arm64.dmg"
hdiutil create -ov -volname "Prospero" -srcfolder "$scratch/stage" -format UDZO "$dmg"
hdiutil verify "$dmg"
(cd "$out" && shasum -a 256 "$(basename "$dmg")" > "$(basename "$dmg").sha256")
echo "$dmg"
