"""The plugin manager: the window that installs and uninstalls the optional plugins."""

import sys
import time

import pytest
from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QMenuBar, QPushButton, QToolButton

from labdag import loader
from labdag.loader import load, optional
from labdag.ui.plugins import installed, set_installed
from labdag.ui.window import Window


@pytest.fixture
def window(app):
    set_installed(set())
    window = Window(load(enabled=set()), {})
    window.show()
    app.processEvents()
    yield window
    window.close()
    set_installed(set())


def plugin(name):
    return next(plugin for plugin in optional() if plugin.name == name)


def others(window):
    _, bar = window.findChildren(QMenuBar)
    return [action.text() for action in bar.actions()]


def wait_for_install(app, manager):
    deadline = time.monotonic() + 30
    while manager.process is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert manager.process is None, "The install did not finish."


def test_plus_button_opens_the_manager_with_a_check_for_each_installed_plugin(
    app, window, monkeypatch
):
    monkeypatch.setattr(loader, "is_installed", lambda package: package != "pypylon")
    set_installed({"ponemah"})
    (plus,) = [
        b for b in window.findChildren(QToolButton) if b.accessibleName() == "Manage plugins"
    ]
    plus.click()
    manager = window.manager
    assert manager.isVisible() and manager.windowTitle() == "Plugins"
    assert list(manager.rows) == ["basler", "matlab", "mne", "mouselite", "ponemah"]
    checked = {
        name for name, (check, *_) in manager.rows.items() if check.pixmap().isNull() is False
    }
    assert checked == {"ponemah"}
    assert manager.rows["ponemah"][3].text() == "Uninstall"
    assert manager.rows["basler"][3].text() == "Install"
    assert manager.rows["basler"][2].text() == "Needs pypylon"
    plus.click()
    assert window.manager is manager


def test_install_and_uninstall_turn_a_plugin_on_and_off_in_the_menu(app, window):
    assert others(window) == []
    window.manage_plugins()
    manager = window.manager
    manager.rows["ponemah"][3].click()
    assert installed() == {"ponemah"} and others(window) == ["Ponemah"]
    assert not manager.rows["ponemah"][0].pixmap().isNull()
    window.search.open()
    assert any(entry[1] == "Ponemah" for entry in window.search.entries)
    window.search.close()
    manager.rows["ponemah"][3].click()
    assert installed() == set() and others(window) == []
    assert manager.rows["ponemah"][0].pixmap().isNull()


def test_install_fetches_missing_libraries_before_turning_the_plugin_on(app, window, monkeypatch):
    monkeypatch.setattr(loader, "is_installed", lambda package: package != "mne")
    commands = []

    def command(extra):
        commands.append(extra)
        return [sys.executable, "-c", "print('fetched', end='')"], None

    monkeypatch.setattr("labdag.ui.plugins.install_command", command)
    window.manage_plugins()
    manager = window.manager
    manager.rows["mne"][3].click()
    assert commands == ["mne"] and manager.process is not None
    assert not manager.rows["ponemah"][3].isEnabled()
    wait_for_install(app, manager)
    assert manager.output.isVisible() and manager.output.toPlainText().endswith("fetched")
    assert installed() == {"mne"} and "MNE" in others(window)
    assert manager.rows["ponemah"][3].isEnabled()


def test_failed_install_leaves_the_plugin_off_and_shows_why(app, window, monkeypatch):
    monkeypatch.setattr(loader, "is_installed", lambda package: False)
    monkeypatch.setattr(
        "labdag.ui.plugins.install_command",
        lambda extra: ([sys.executable, "-c", "import sys; sys.exit(3)"], None),
    )
    window.manage_plugins()
    manager = window.manager
    manager.rows["basler"][3].click()
    wait_for_install(app, manager)
    assert installed() == set() and others(window) == []
    assert manager.rows["basler"][2].text() == "Install failed: exit code 3"
    assert manager.rows["basler"][3].text() == "Install" and manager.rows["basler"][3].isEnabled()


def test_manager_shows_why_an_installed_plugin_did_not_load(app):
    set_installed({"mne"})
    try:
        window = Window(load(enabled=set()), {"mne": "No module named 'mne'"})
        window.manage_plugins()
        assert window.manager.rows["mne"][2].text() == "Did not load: No module named 'mne'"
        window.close()
    finally:
        set_installed(set())


def test_plugins_folder_button_opens_the_bundled_plugins_folder(app, window, monkeypatch):
    opened = []
    monkeypatch.setattr(QDesktopServices, "openUrl", lambda url: opened.append(url) or True)
    window.manage_plugins()
    (button,) = [
        b for b in window.manager.findChildren(QPushButton) if b.text() == "Plugins Folder"
    ]
    assert not button.icon().isNull()
    button.click()
    assert opened == [QUrl.fromLocalFile(str(loader.BUNDLED))]
