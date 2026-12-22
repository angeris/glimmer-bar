#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
[ -x .venv/bin/python ] || uv sync --locked --managed-python --python 3.12
python=.venv/bin/python
base=$("$python" -c 'import sys; print(sys.base_prefix)')
lib=$("$python" -c 'import sys; print("lib/python%d.%d" % sys.version_info[:2])')
name=$(plutil -extract CFBundleExecutable raw mac/Info.plist)
version=$(plutil -extract CFBundleShortVersionString raw mac/Info.plist)
app=build/$name.app
archive=build/$name-$version.zip
res=$app/Contents/Resources
engine=$res/engine
icons=.run/mac/Glimmer.iconset
mkdir -p "$icons" "$app/Contents/MacOS" "$engine/bin" "$engine/$lib"
cp mac/Info.plist "$app/Contents/"
swiftc -O -parse-as-library mac/Glimmer.swift -o "$app/Contents/MacOS/$name"
swiftc -parse-as-library mac/Artwork.swift -o .run/mac/icon
.run/mac/icon "$icons"
iconutil -c icns "$icons" -o "$res/Glimmer.icns"

# uv's managed macOS interpreter is relocatable. Keep the weights in the HF cache.
cp -L "$python" "$engine/bin/python3"
cp serve.py glimmer.py metal.py chat.py verify.metal mac/app_setup.py "$engine/"
rsync -a --delete --exclude __pycache__ --exclude '*.pyc' --exclude '/site-packages' \
    --exclude 'test' --exclude 'idlelib' --exclude 'tkinter' --exclude '_tkinter*' \
    "$base/$lib/" "$engine/$lib/"
rsync -a --delete --exclude __pycache__ --exclude '*.pyc' --exclude 'tests' \
    --exclude '/mlx/include' ".venv/$lib/site-packages/" "$engine/$lib/site-packages/"
codesign --force --sign - "$app"
codesign --verify --deep --strict "$app"
ditto -c -k --keepParent --norsrc "$app" "$archive"
du -sh "$app" "$archive"
