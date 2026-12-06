"""Unit tests for the screen plugin: mss on macOS and X11, the desktop
portal under Wayland. No real screen and no real D-Bus: the capture
functions are replaced."""

import base64
import sys
from io import BytesIO

import pytest
from PIL import Image

from iris.plugins import screen


@pytest.fixture
def linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("XDG_SESSION_TYPE", raising=False)


def test_a_wayland_display_is_a_wayland_session(linux, monkeypatch):
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    assert screen.wayland_session()


def test_a_wayland_session_type_is_a_wayland_session(linux, monkeypatch):
    monkeypatch.setenv("XDG_SESSION_TYPE", "wayland")
    assert screen.wayland_session()


def test_an_x11_session_is_not(linux, monkeypatch):
    monkeypatch.setenv("XDG_SESSION_TYPE", "x11")
    assert not screen.wayland_session()


def test_macos_is_never_a_wayland_session(monkeypatch):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    assert not screen.wayland_session()


def test_the_portal_answers_on_the_path_made_of_the_sender_and_token():
    path = screen.request_path(":1.42", "iris0abc")
    assert path == "/org/freedesktop/portal/desktop/request/1_42/iris0abc"


class FakeShot:
    size = (4, 2)
    rgb = bytes([200, 100, 50]) * 8


class FakeMss:
    monitors = [None, {"left": 0, "top": 0, "width": 4, "height": 2}]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def grab(self, monitor):
        return FakeShot()


def refuse(*args, **kwargs):
    raise AssertionError("the wrong way to capture the screen was taken")


def test_wayland_captures_through_the_portal(monkeypatch):
    monkeypatch.setattr(screen, "wayland_session", lambda: True)
    monkeypatch.setattr(screen.mss, "mss", refuse)
    monkeypatch.setattr(screen, "capture_screen_portal", lambda: {"success": True, "via": "portal"})
    assert screen.capture_screen() == {"success": True, "via": "portal"}


def test_elsewhere_mss_captures(monkeypatch):
    monkeypatch.setattr(screen, "wayland_session", lambda: False)
    monkeypatch.setattr(screen.mss, "mss", FakeMss)
    monkeypatch.setattr(screen, "capture_screen_portal", refuse)
    result = screen.capture_screen()
    assert result["success"]
    assert base64.b64decode(result["image"])[:2] == b"\xff\xd8"


@pytest.fixture
def portal(monkeypatch):
    """The portal reachable, answering as the test sets."""
    monkeypatch.setattr(screen, "HAS_PORTAL", True)

    def answer(code, uri=""):
        monkeypatch.setattr(screen, "_portal_screenshot", lambda: (code, uri))

    return answer


def test_a_refused_screenshot_tells_the_user(portal):
    portal(1)
    result = screen.capture_screen_portal()
    assert not result["success"]
    assert result["notice"] == screen.PORTAL_REFUSED


def test_a_failing_portal_tells_the_user(monkeypatch):
    monkeypatch.setattr(screen, "HAS_PORTAL", True)

    def failing():
        raise RuntimeError("org.freedesktop.DBus.Error.ServiceUnknown")

    monkeypatch.setattr(screen, "_portal_screenshot", failing)
    result = screen.capture_screen_portal()
    assert not result["success"]
    assert "ServiceUnknown" in result["message"]
    assert result["notice"] == screen.PORTAL_REFUSED


def test_without_jeepney_the_user_is_told(monkeypatch):
    monkeypatch.setattr(screen, "HAS_PORTAL", False)
    monkeypatch.setattr(screen, "_portal_screenshot", refuse)
    result = screen.capture_screen_portal()
    assert not result["success"]
    assert result["notice"] == screen.PORTAL_REFUSED


def test_a_granted_screenshot_becomes_a_jpeg_and_its_file_goes(portal, tmp_path):
    # A name with spaces, as the portal's URI escapes them
    png = tmp_path / "Screenshot from today.png"
    Image.new("RGB", (3840, 1080), (30, 60, 90)).save(png)
    portal(0, png.as_uri())

    result = screen.capture_screen_portal()

    assert result["success"]
    image = Image.open(BytesIO(base64.b64decode(result["image"])))
    assert image.format == "JPEG"
    assert image.size == (1920, 540)
    assert not png.exists()


def test_an_unreadable_screenshot_tells_the_user_and_its_file_goes(portal, tmp_path):
    broken = tmp_path / "shot.png"
    broken.write_bytes(b"not a png")
    portal(0, broken.as_uri())

    result = screen.capture_screen_portal()

    assert not result["success"]
    assert result["notice"] == screen.PORTAL_REFUSED
    assert not broken.exists()
