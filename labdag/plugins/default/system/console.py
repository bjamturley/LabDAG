"""Run commands with local shells."""

import os
import shutil
import subprocess
from functools import partial

import labdag as ld

MENU = "system"
# The program names that each shell looks up on PATH, in order of preference, then the arguments that make
# the shell read the command from stdin.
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
    shell = ld.In(ld.Text, "PowerShell" if os.name == "nt" else "Bash", choices=tuple(SHELLS), is_required=True)
    command = ld.In(ld.Text, is_multiline=True, is_required=True)
    trigger = ld.In(ld.Trigger, place="header")
    stdout = ld.Out(ld.Text)
    stderr = ld.Out(ld.Text)
    exit_code = ld.Out(ld.Number)
    done = ld.Out(ld.Trigger)

    def __init__(self, graph: ld.Graph):
        super().__init__(graph)
        self.process = None

    def update(self, ports: set[str]):
        if "trigger" not in ports:
            return
        if self.process is not None:
            raise ValueError("A command is already active.")
        programs, *arguments = SHELLS[self.shell]
        program = next(filter(None, map(shutil.which, programs)), None)
        if program is None:
            raise FileNotFoundError(f"Cannot find {' or '.join(programs)} on PATH.")
        script = self.command.replace("\r\n", "\n").encode("utf-8")
        process = self.process = subprocess.Popen(
            [program, *arguments],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, "WSL_UTF8": "1"} if self.shell == "WSL" else None,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        self.run_in_background(
            partial(self.collect, process, script),
            partial(self.finish, process),
            on_error=partial(setattr, self, "process", None),
        )

    @staticmethod
    def collect(process: subprocess.Popen[bytes], script: bytes) -> tuple[bytes, bytes]:
        with process:
            return process.communicate(script)

    def finish(self, process: subprocess.Popen[bytes], output: tuple[bytes, bytes]):
        self.process = None
        stdout, stderr = output
        self.stdout = stdout.decode("utf-8", errors="replace")
        self.stderr = stderr.decode("utf-8", errors="replace")
        self.exit_code = process.returncode
        self.done = True

    def stop(self):
        if self.process is not None:
            self.process.kill()
            self.process = None
