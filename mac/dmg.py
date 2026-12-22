"""Finder layout for mac/build.sh --dmg."""
from pathlib import Path

app = Path(defines["app"])
files = [str(app)]
symlinks = {"Applications": "/Applications"}
icon = str(app / "Contents/Resources/Glimmer.icns")
background = "builtin-arrow"
window_rect = ((160, 160), (640, 240))
icon_size = 112
icon_locations = {app.name: (146, 112), "Applications": (494, 112)}
