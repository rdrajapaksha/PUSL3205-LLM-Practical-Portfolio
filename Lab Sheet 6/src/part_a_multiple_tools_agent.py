"""Part A extension - Calculator, date/time, Notepad, files and system tools."""

from datetime import datetime
from pathlib import Path
import platform
import subprocess
import sys
import time

import psutil
from langchain_core.tools import tool

from src.agent_core import run_chat
from src.config import WORKSPACE_DIR
from src.safe_calculator import calculate
from src.desktop_tools import open_windows_calculator


def _inside_workspace(path_text: str) -> Path:
    """Resolve a path and prevent access outside the configured workspace."""
    candidate = Path(path_text).expanduser()
    if not candidate.is_absolute():
        candidate = WORKSPACE_DIR / candidate
    candidate = candidate.resolve()
    root = WORKSPACE_DIR.resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError(f"Path must stay inside the lab workspace: {root}")
    return candidate


@tool
def calculator(expression: str) -> str:
    """Calculate an expression and open Windows Calculator."""
    result = calculate(expression)
    if result.startswith("Error:"):
        return result
    desktop_status = open_windows_calculator(expression)
    return f"Calculated result: {result}. {desktop_status}"


@tool
def get_current_datetime() -> str:
    """Return the current date and time in Asia/Colombo."""
    try:
        from zoneinfo import ZoneInfo
        current = datetime.now(ZoneInfo("Asia/Colombo"))
    except Exception:
        current = datetime.now().astimezone()
    return current.strftime("%Y-%m-%d %H:%M:%S %Z")


@tool
def open_notepad_and_write(text: str) -> str:
    """Open Windows Notepad and type the supplied text into it."""
    if sys.platform != "win32":
        return "This tool is available only on Windows."
    try:
        import pyautogui
        import pygetwindow
        process = subprocess.Popen(["notepad.exe"])
        time.sleep(1.5)
        windows = pygetwindow.getWindowsWithTitle("Notepad")
        if not windows:
            return "Notepad was launched, but its window was not found. No keyboard input was sent."
        windows[0].activate()
        time.sleep(0.3)
        pyautogui.write(text, interval=0.02)
        return f"Notepad opened and text entered. Process ID: {process.pid}"
    except Exception as exc:
        return f"Could not automate Notepad: {type(exc).__name__}: {exc}"


@tool
def search_files(directory: str, extension: str = "") -> str:
    """Find files by optional extension inside the configured lab workspace."""
    folder = _inside_workspace(directory)
    if not folder.exists() or not folder.is_dir():
        return f"Directory does not exist: {folder}"
    suffix = extension.strip().lower()
    if suffix and not suffix.startswith("."):
        suffix = "." + suffix
    matches = [str(path) for path in folder.rglob("*") if path.is_file() and (not suffix or path.suffix.lower() == suffix)]
    if not matches:
        return "No matching files were found."
    return "\n".join(matches[:200]) + (f"\n... and {len(matches) - 200} more" if len(matches) > 200 else "")


@tool
def create_text_file(relative_path: str, content: str) -> str:
    """Create a UTF-8 text file inside the configured lab workspace."""
    target = _inside_workspace(relative_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"Created file: {target}"


@tool
def get_system_information() -> str:
    """Return operating system, processor and memory information."""
    memory = psutil.virtual_memory()
    return (
        f"Operating system: {platform.platform()}\n"
        f"Processor: {platform.processor() or 'Not reported'}\n"
        f"CPU cores: {psutil.cpu_count(logical=False) or 'Unknown'} physical / {psutil.cpu_count(logical=True) or 'Unknown'} logical\n"
        f"Total RAM: {memory.total / (1024 ** 3):.2f} GB\n"
        f"Available RAM: {memory.available / (1024 ** 3):.2f} GB"
    )


def approve_file_creation(tool_name: str, args: dict) -> bool:
    """Ask before writing a file to disk."""
    if tool_name != "create_text_file":
        return True
    print(f"\nThe agent wants to create: {args.get('relative_path', '(unknown path)')}")
    return input("Allow this file creation? Type YES: ").strip() == "YES"


TOOLS = [calculator, get_current_datetime, open_notepad_and_write, search_files, create_text_file, get_system_information]
SYSTEM_PROMPT = f"""You are a Windows desktop assistant.
Choose the correct tool for the user's request. Use tools instead of inventing results.
File search and file creation are restricted to this workspace: {WORKSPACE_DIR}
For file searches, use the workspace directory when the user says 'my folder'.
Never claim an action succeeded unless the tool confirms it."""


if __name__ == "__main__":
    print(f"Lab workspace: {WORKSPACE_DIR}")
    run_chat(TOOLS, SYSTEM_PROMPT, approval_handler=approve_file_creation)
