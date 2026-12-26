"""The user manual has to describe the current program."""

import os
import re

import pytest
from conftest import ROOT

from toolboxClass.version import __version__

DOCS = os.path.join(ROOT, "docs")


def manual():
    with open(os.path.join(DOCS, "UserManual.md"), encoding="utf-8") as f:
        return f.read()


def menu_paths(menu, start=()):
    """Return all entries like ("File", "Export", "Features")."""
    paths = []
    for action in menu.actions():
        path = (*start, action.text().replace("&", "").rstrip("."))
        paths.append(path)
        if action.menu():
            paths += menu_paths(action.menu(), path)
    return paths


def test_version():
    assert "describes version %s " % __version__ in manual()


def test_images_exist():
    names = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", manual())
    assert len(names) > 5
    for name in names:
        assert os.path.isfile(os.path.join(DOCS, name)), name
    # images which are not used any more
    assert {os.path.basename(n) for n in names} == set(os.listdir(os.path.join(DOCS, "images")))


def test_menu_entries_exist(app):
    paths = menu_paths(app.root.menuBar())
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as f:
        text = manual() + f.read()
    entries = set(re.findall(r"`((?:File|Edit|View|Calibration|Help) > [^`]+)`", text))
    assert len(entries) > 10
    for entry in entries:
        assert tuple(entry.split(" > ")) in paths, entry


@pytest.mark.parametrize(
    "name, keys",
    re.findall(r"`(?:[^`]+ > )([^`>]+)` \(`([^`]+)`\)", manual()),
)
def test_shortcuts(app, name, keys):
    action = next(
        a for a in vars(app.gui).values() if getattr(a, "text", str)().rstrip(".") == name
    )
    assert keys in [s.toString() for s in action.shortcuts()]
