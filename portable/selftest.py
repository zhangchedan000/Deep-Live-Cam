"""Build check of the packaged app, run with its own bundled Python:

    python\\python.exe portable\\selftest.py <app folder>

Opens the main window off screen, opens the translator tab and the settings
tab, and loads the native parts the translator needs. Exit code 0 = ok.
"""

import os
import sys
import tempfile
import traceback

for stream in (sys.stdout, sys.stderr):  # a CI console may not take Chinese
    stream.reconfigure(errors="backslashreplace")
app_dir = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.getcwd())
sys.path.insert(0, app_dir)
os.chdir(app_dir)
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["DLC_DATA_DIR"] = tempfile.mkdtemp(prefix="dlc-selftest-")
if sys.platform == "win32":
    torch_lib = os.path.join(sys.prefix, "Lib", "site-packages", "torch", "lib")
    if os.path.isdir(torch_lib):
        os.add_dll_directory(torch_lib)
        os.environ["PATH"] = torch_lib + os.pathsep + os.environ["PATH"]


def check_ocr() -> None:
    """Windows OCR reads a rendered comment (screen-capture comments)."""
    import asyncio

    from PIL import Image, ImageDraw, ImageFont

    from live_translator import screen_ocr

    image = Image.new("RGB", (520, 60), (22, 24, 30))
    try:
        font = ImageFont.truetype("arial.ttf", 22)
    except OSError:
        font = ImageFont.load_default()
    ImageDraw.Draw(image).text((10, 15), "mike77: how much is shipping", fill=(235, 235, 235), font=font)
    try:
        ocr = screen_ocr.WindowsOcr()
    except screen_ocr.OcrUnavailable as exc:
        print("ocr unavailable on this machine:", exc)  # needs an English OCR pack, not a build fault
        return
    lines = asyncio.run(ocr.recognize(image))
    print("ocr", lines)
    if not any("shipping" in line.lower() for line in lines):
        raise RuntimeError(f"Windows OCR misread the test comment: {lines}")


def main() -> int:
    from unittest.mock import patch

    import azure.cognitiveservices.speech as speech
    from TikTokLive import TikTokLiveClient

    from live_translator import audio
    from modules import app_update
    import modules.ui as ui

    print("version", app_update.VERSION, "runtime", app_update.RUNTIME)
    if app_update.VERSION == "dev":
        raise RuntimeError("modules/_build.py missing")
    print("sounddevice", audio.sd is not None, audio.SD_ERROR or "")
    if audio.sd is None:
        raise RuntimeError("sounddevice (PortAudio) did not load")
    fmt = speech.audio.AudioStreamFormat(samples_per_second=16000, bits_per_sample=16, channels=1)
    speech.audio.PushAudioInputStream(stream_format=fmt).close()
    print("azure speech", speech.__version__)
    TikTokLiveClient(unique_id="selftest")
    print("tiktoklive ok")
    check_ocr()

    with patch.object(ui, "get_available_cameras", return_value=([0], ["Camera"])):
        ui.init(lambda: None, lambda: None, "zh")
        window = ui._MAIN
        window.show()
        ui._APP.processEvents()
        window._ensure_translator()
        ui._APP.processEvents()
        if window._translator is None:
            raise RuntimeError(f"translator failed: {window._translator_error}")
        if not window.translator_area.isAncestorOf(window._translator.start_btn):
            raise RuntimeError("translator controls are not on the live page")
        checks = window.live_checks()  # registry lookups and the translator's devices, on real Windows
        print("live checks:", [(c.level, c.text[:30]) for c in checks])
        from modules import live_connect
        from modules.live_connect_ui import LiveConnectDialog

        print("streaming apps:", [(s.name, bool(s.exe)) for s in live_connect.detect()])
        LiveConnectDialog(window, window.live_checks).deleteLater()
        window.tabs.setCurrentIndex(2)
        ui._APP.processEvents()
        window._shutdown_translator()
    print("window ok: tabs", [window.tabs.tabText(i) for i in range(window.tabs.count())])
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception:
        traceback.print_exc()
        code = 1
    print("SELFTEST", "OK" if code == 0 else "FAILED", flush=True)
    os._exit(code)  # skip Qt teardown of the never-shown window
