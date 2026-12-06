"""The screen: Iris looks at what is on the user's monitor when asked."""

import base64
import os
import secrets
import sys
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np

from iris.plugin import Plugin, PluginContext, Tool

try:
    import mss
    import mss.tools
    from PIL import Image

    HAS_SCREEN = True
except ImportError:
    HAS_SCREEN = False

# Under Wayland only the desktop portal reads the screen, asked over D-Bus
try:
    from jeepney import DBusAddress, MatchRule, message_bus, new_method_call
    from jeepney.io.blocking import Proxy, open_dbus_connection
    from jeepney.wrappers import unwrap_msg

    HAS_PORTAL = True
except ImportError:
    HAS_PORTAL = False

DESCRIPTION = (
    "Take a screenshot of the user's physical computer screen."
    " Use ONLY when they ask about what is on their screen,"
    " monitor, or desktop. NEVER use this to read websites"
    " - use 'browse' for that."
)
GUIDANCE = (
    "- 'capture_screen' function: Screenshot of the user's PHYSICAL computer screen.\n"
    "  * ONLY use when they ask about what is on their screen, desktop, or open applications\n"
    "  * NEVER use this to read websites - use 'browse' for websites\n"
    "  * 'page', 'article', 'headline', 'website' refer to the WEB, not the screen\n"
)
# Where macOS lets an app record the screen; it asks the app to be reopened
MAC_PERMISSION = (
    "Allow Iris under System Settings > Privacy & Security > Screen Recording, then reopen Iris."
)

# The desktop portal, which takes screenshots for apps under Wayland
PORTAL = "org.freedesktop.portal.Desktop"
PORTAL_PATH = "/org/freedesktop/portal/desktop"
# The first time, the desktop may ask the user whether Iris may take them
PORTAL_TIMEOUT = 60
PORTAL_REFUSED = (
    "Iris could not capture the screen: the desktop refused it, or has no screenshot portal."
)
# Vision models don't need full resolution
MAX_DIMENSION = 1920


def _refused(what: str) -> dict:
    """A capture the system gave nothing of. On macOS that is how an app
    that may not record the screen is answered, which only the user can
    change: they are told as well as the model."""
    if sys.platform != "darwin":
        return {"success": False, "message": f"{what}, so the screen could not be seen."}
    return {
        "success": False,
        "message": f"{what}: Iris may not record the screen. {MAC_PERMISSION}",
        "notice": f"Iris may not record the screen. {MAC_PERMISSION}",
    }


def wayland_session() -> bool:
    """Whether Iris runs in a Wayland session on Linux, where an X11 client
    such as mss cannot read other windows."""
    return sys.platform == "linux" and bool(
        os.environ.get("WAYLAND_DISPLAY") or os.environ.get("XDG_SESSION_TYPE") == "wayland"
    )


def request_path(unique_name: str, token: str) -> str:
    """Where the portal answers a request: its sender's unique bus name,
    without the colon and with underscores for dots, and the request's token."""
    sender = unique_name.lstrip(":").replace(".", "_")
    return f"{PORTAL_PATH}/request/{sender}/{token}"


def _encoded(image: "Image.Image") -> dict:
    """A captured screen, scaled down for vision models, as a JPEG result."""
    if image.width > MAX_DIMENSION or image.height > MAX_DIMENSION:
        ratio = min(MAX_DIMENSION / image.width, MAX_DIMENSION / image.height)
        new_size = (int(image.width * ratio), int(image.height * ratio))
        image = image.resize(new_size, Image.Resampling.LANCZOS)

    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=85)
    image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return {"success": True, "image": image_base64, "message": "Screen captured"}


def _portal_screenshot() -> tuple[int, str]:
    """Ask the desktop portal for a screenshot, without its dialog. Returns
    the portal's answer (0 when it took one) and the file:// URI of the PNG
    it wrote."""
    token = f"iris{secrets.token_hex(8)}"
    with open_dbus_connection(bus="SESSION") as connection:
        # Subscribed before asking, so the answer cannot arrive unheard
        rule = MatchRule(
            type="signal",
            interface="org.freedesktop.portal.Request",
            member="Response",
            path=request_path(connection.unique_name, token),
        )
        Proxy(message_bus, connection).AddMatch(rule)
        with connection.filter(rule) as answers:
            screenshot = DBusAddress(
                PORTAL_PATH, bus_name=PORTAL, interface="org.freedesktop.portal.Screenshot"
            )
            options = {"handle_token": ("s", token), "interactive": ("b", False)}
            call = new_method_call(screenshot, "Screenshot", "sa{sv}", ("", options))
            unwrap_msg(connection.send_and_get_reply(call, timeout=PORTAL_TIMEOUT))
            code, results = connection.recv_until_filtered(answers, timeout=PORTAL_TIMEOUT).body
    return code, results.get("uri", ("s", ""))[1]


def _portal_failed(what: str) -> dict:
    """The portal took no screenshot, which the user may be able to change:
    they are told as well as the model."""
    return {
        "success": False,
        "message": f"{what}, so the screen could not be seen. {PORTAL_REFUSED}",
        "notice": PORTAL_REFUSED,
    }


def capture_screen_portal() -> dict:
    """Capture the screen through the desktop portal (Wayland). The PNG it
    writes for the request is read and then removed."""
    if not HAS_PORTAL:
        return _portal_failed("The screen portal cannot be reached (jeepney is missing)")
    try:
        code, uri = _portal_screenshot()
    except Exception as e:
        return _portal_failed(f"The screen portal failed: {e}")
    if code != 0 or not uri.startswith("file://"):
        return _portal_failed("The desktop took no screenshot")
    path = Path(unquote(urlparse(uri).path))
    try:
        with Image.open(path) as png:
            image = png.convert("RGB")
    except Exception as e:
        return _portal_failed(f"The screenshot could not be read: {e}")
    finally:
        path.unlink(missing_ok=True)
    return _encoded(image)


def capture_screen(**kwargs) -> dict:
    """
    Capture a screenshot of the user's primary screen.

    Args:
        **kwargs: Ignored - accepts any arguments the model might pass

    Returns:
        Dict with 'success', 'image', and 'message' keys
    """
    if wayland_session():
        return capture_screen_portal()
    try:
        with mss.mss() as sct:
            screenshot = sct.grab(sct.monitors[1])

            # Empty or black: screen recording was refused
            if screenshot.size[0] == 0 or screenshot.size[1] == 0:
                return _refused("The screen capture came back empty")

            image = Image.frombytes("RGB", screenshot.size, screenshot.rgb)
            if np.array(image).max() == 0:
                return _refused("The screen capture came back black")

            return _encoded(image)

    except Exception as e:
        if sys.platform == "darwin":
            return {
                "success": False,
                "message": f"Error capturing screen: {e}. {MAC_PERMISSION}",
                "notice": f"Iris could not capture the screen. {MAC_PERMISSION}",
            }
        return {"success": False, "message": f"Error capturing screen: {e}"}


class Screen(Plugin):
    id = "screen"
    name = "Screen"

    def available(self) -> bool:
        return HAS_SCREEN

    def tools(self, context: PluginContext) -> list[Tool]:
        return [
            Tool(
                name="capture_screen",
                description=DESCRIPTION,
                run=capture_screen,
                guidance=GUIDANCE,
                activity="capturing_screen",
                label="Looked at your screen",
            )
        ]


plugin = Screen()
