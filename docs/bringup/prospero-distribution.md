# Prospero launcher and distribution

The SwiftUI home screen uses local game artwork, a horizontal library, search,
persistent selection, and global settings for actual core launch arguments.
Window size does not change the game's internal rendering resolution.
MetalFX is explicitly unavailable until a backend implementation exists.

The About tab checks GitHub Releases at startup by default and on demand.
Stable excludes prereleases; Preview accepts both. Use a new numeric X.Y.Z
version for each distributed build. The checker only opens the official release
page; it never downloads or executes an unsigned replacement. Signed automatic
installation (e.g. Sparkle with Developer ID/notarization and a signed feed)
is a separate milestone. Game controllers and individual game profiles remain
future work.

A bundled core runs in ~/Library/Application Support/Prospero/Runtime so that
updates do not replace the saves or caches it creates there. Custom and adjacent
development cores retain their previous working directory. Existing development
saves are not automatically migrated.

To package a freshly built core:

    bash tools/build_prospero_macos.sh ../build
    bash tools/package_prospero_dmg.sh ../build/kytx/kyty_emulator ../dist 0.1.1

The package checks architecture, system dylib dependencies, nested signatures,
DMG integrity, and writes a SHA-256 checksum. The minimum macOS version is
derived from the core binary. FEXCore is statically linked. The build is ad-hoc
signed, not Apple-notarized; Gatekeeper may prevent opening it on another Mac.
No game content, local caches, or development builds should be uploaded.

The separate GitHub Actions workflow builds and tests a clean ARM64 checkout
using the pinned FEXCore revision and Xcode 27.2. Manual dispatch creates a test
artifact only. After validating that artifact and third-party license/source
distribution requirements, an explicit numeric version tag triggers publication
of a prerelease. The legacy upstream workflow is unchanged.

Local packaging smoke test: a development core from 12 December was used
to verify packaging on the M4. The DMG mounted read-only, contained the ARM64
core and Applications symlink, and passed signature and image verification.
It was not published as a fresh build. No gameplay claim is made.
