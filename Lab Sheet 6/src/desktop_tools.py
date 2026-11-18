"""Small Windows desktop automation helpers."""

import subprocess
import sys
import time


def open_windows_calculator(expression: str) -> str:
    """Open Windows Calculator and type an arithmetic expression."""
    if sys.platform != "win32":
        return "Windows Calculator automation is available only on Windows."
    try:
        import pyautogui
        import pygetwindow

        safe_expression = expression.replace("×", "*").replace("÷", "/").replace("−", "-")
        process = subprocess.Popen(["calc.exe"])
        time.sleep(1.5)
        windows = pygetwindow.getWindowsWithTitle("Calculator")
        if not windows:
            return "Windows Calculator was launched, but its window was not found. No keyboard input was sent."
        windows[0].activate()
        time.sleep(0.4)
        pyautogui.hotkey("ctrl", "a")
        pyautogui.write(safe_expression, interval=0.08)
        pyautogui.press("enter")
        return f"Windows Calculator opened and calculation entered (process ID {process.pid})."
    except Exception as exc:
        return f"Windows Calculator UI automation failed: {type(exc).__name__}: {exc}"
