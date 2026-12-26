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
exe = EXE(
    PYZ(a.pure),
    a.scripts,
    a.binaries,
    a.datas,
    name="MRT-Camera-Calibration-Toolbox",
    # no additional window with a terminal
    console=False,
)
