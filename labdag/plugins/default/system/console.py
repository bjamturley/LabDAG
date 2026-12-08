"""Run commands with local shells."""

import os
import shutil
import subprocess
from functools import partial

import labdag as ld

MENU = "system"
SHELLS = {
    "PowerShell": (
        ("pwsh", "powershell"),
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        (
            "[Console]::InputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)\n"
            ". ([ScriptBlock]::Create([Console]::In.ReadToEnd()))"
        ),
    ),
    "Bash": (("bash",), "-s"),
    "WSL": (("wsl.exe",), "--exec", "/bin/sh", "-s"),
    "Zsh": (("zsh",), "-s"),
}


class Console(ld.Node):
    """Run a command in the selected shell. Send stdout, stderr, and the exit code before done."""

    KIND = "labdag.console"
    shell = ld.In(ld.Text, "PowerShell" if os.name == "nt" else "Bash", choices=tuple(SHELLS))
    command = ld.In(ld.Text, is_multiline=True)
    trigger = ld.In(ld.Trigger, place="header")
    stdout = ld.Out(ld.Text)
    stderr = ld.Out(ld.Text)
    exit_code = ld.Out(ld.Number)
    done = ld.Out(ld.Trigger)

    def __init__(self, graph: ld.Graph) -> None:
        super().__init__(graph)
        self.process = None

    def update(self, ports: set[str]):
        if "trigger" not in ports:
            return
        if self.process is not None:
            raise ValueError("A command is already active.")
        programs, *args = SHELLS[self.shell]
        program = next((path for exe in programs if (path := shutil.which(exe))), None)
        if program is None:
            raise FileNotFoundError(f"Cannot find {' or '.join(programs)} on PATH.")
        script = self.command.replace("\r\n", "\n").encode("utf-8")
        process = self.process = subprocess.Popen(  # noqa: S603 - Launch the shell selected from SHELLS.
            [program, *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "WSL_UTF8": "1"} if self.shell == "WSL" else None,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        self.background(partial(self.collect, process, script), partial(self.finish, process))

    @staticmethod
    def collect(process: subprocess.Popen[bytes], script: bytes) -> tuple[bytes, bytes] | OSError:
        try:
            with process:
                return process.communicate(script)
        except OSError as error:
            return error

    def finish(self, process: subprocess.Popen[bytes], result: tuple[bytes, bytes] | OSError):
        self.process = None
        if isinstance(result, OSError):
            raise result
        stdout, stderr = result
        self.stdout = stdout.decode("utf-8", errors="replace")
        self.stderr = stderr.decode("utf-8", errors="replace")
        self.exit_code = process.returncode
        self.done = True

    def stop(self):
        if self.process is not None:
            self.process.kill()
            self.process = None
