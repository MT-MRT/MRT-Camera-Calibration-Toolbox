# Creates a single executable file with Python and all libraries: make exe
import os

datas = [
    ("icons", "icons"),
    ("docs/UserManual.pdf", "docs"),
    ("LICENSE", "."),
]
for language in ("de", "en"):
    folder = os.path.join("toolboxClass", "locales", language, "LC_MESSAGES")
    datas.append((os.path.join(folder, "base.mo"), folder))

a = Analysis(
    ["main.py"],
    datas=datas,
    excludes=["tkinter", "pytest"],
)
# Fonts are configured by the system. Older versions of these libraries can not
# read its files, so use those of the system together with their dependencies.
SYSTEM_LIBRARIES = (
    "libfontconfig.so",
    "libfreetype.so",
    "libexpat.so",
    "libpng16.so",
    "libbrotlicommon.so",
    "libbrotlidec.so",
    "libuuid.so",
    "libz.so",
)
a.binaries = [b for b in a.binaries if not os.path.basename(b[0]).startswith(SYSTEM_LIBRARIES)]
exe = EXE(
    PYZ(a.pure),
    a.scripts,
    a.binaries,
    a.datas,
    name="MRT-Camera-Calibration-Toolbox",
    # no additional window with a terminal
    console=False,
)
