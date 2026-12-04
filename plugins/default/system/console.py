"""Run commands with local shells."""

import os
import shutil
import subprocess
import threading
from functools import partial

import labdag as ld

MENU = "system"
SHELLS = {
    "PowerShell": (
        ("pwsh", "powershell"),
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        "[Console]::InputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)\n"
        ". ([ScriptBlock]::Create([Console]::In.ReadToEnd()))",
    ),
    "Bash": (("bash",), "-s"),
    "WSL": (("wsl.exe",), "--exec", "/bin/sh", "-s"),
    "Zsh": (("zsh",), "-s"),
}


class Console(ld.Node):
    """Run a command in the selected shell. Send stdout, stderr, and the exit code before done."""

    shell = ld.In(ld.Text, "PowerShell" if os.name == "nt" else "Bash", choices=tuple(SHELLS))
    command = ld.In(ld.Text)
    trigger = ld.In(ld.Trigger)
    stdout = ld.Out(ld.Text)
    stderr = ld.Out(ld.Text)
    exit_code = ld.Out(ld.Number)
    done = ld.Out(ld.Trigger)

    process = None

    def update(self, ports):
        if "trigger" not in ports:
            return
        if self.process is not None:
            raise ValueError("A command is already active.")
        programs, *args = SHELLS[self.shell]
        program = next((path for exe in programs if (path := shutil.which(exe))), None)
        if program is None:
            raise FileNotFoundError(f"Cannot find {' or '.join(programs)} on PATH.")
        script = self.command.replace("\r\n", "\n").encode("utf-8")
        self.process = subprocess.Popen(
            [program, *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "WSL_UTF8": "1"} if self.shell == "WSL" else None,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        threading.Thread(
            target=self.collect, args=(self.process, script), name=self.shell, daemon=True
        ).start()

    def collect(self, process, script):
        try:
            with process:
                result = process.communicate(script)
        except OSError as error:
            result = error
        self.graph.queue(
            partial(self.graph.call, self.finish, process, result),
            self,
            active=lambda: self.process is process,
        )

    def finish(self, process, result):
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
