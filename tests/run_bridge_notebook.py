"""Run the downloaded notebook with simulated Colab upload and download controls."""

import json
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace


def execute_notebook(notebook_file):
    source = json.loads(notebook_file.read_text())
    assert source["nbformat"] == 4
    environment = {}
    for cell in source["cells"]:
        if cell["cell_type"] != "code" or cell["source"][0].startswith("%pip"):
            continue
        exec(compile("".join(cell["source"]), notebook_file.name, "exec"), environment)


def run_notebook(notebook_file, job_file, destination, expected="forge-run.forge-result"):
    downloaded = []

    def download(name):
        destination.write_bytes(Path(name).read_bytes())
        downloaded.append(name)

    colab = ModuleType("google.colab")
    colab.files = SimpleNamespace(upload=lambda: {job_file.name: job_file.read_bytes()}, download=download)
    sys.modules["google.colab"] = colab
    os.chdir(destination.parent)
    execute_notebook(notebook_file)
    assert downloaded == [expected]


if __name__ == "__main__":
    run_notebook(*(Path(argument).resolve() for argument in sys.argv[1:4]), *sys.argv[4:])
