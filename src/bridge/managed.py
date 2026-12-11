"""Run a Forge training package mounted by Hugging Face Jobs."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

from huggingface_hub import HfApi


def main():
    package, repository = sys.argv[1:]
    token = os.environ["HF_TOKEN"]
    with tempfile.TemporaryDirectory() as temporary:
        work = Path(temporary)
        with ZipFile(package) as source:
            for name in ("train_forge.py", "forge_minilm.py", "forge_spectrum.py"):
                if name not in source.namelist():
                    continue
                if source.getinfo(name).file_size > 512 * 1024:
                    raise ValueError("The Forge runner exceeds the job size limit.")
                (work / name).write_bytes(source.read(name))
        output = work / "forge-run.forge-result"
        environment = os.environ.copy()
        environment.pop("HF_TOKEN", None)
        subprocess.run(
            [sys.executable, str(work / "train_forge.py"), package, "--output", str(output)],
            env=environment, check=True,
        )
        HfApi(token=token).upload_file(
            path_or_fileobj=output, path_in_repo=output.name, repo_id=repository,
            repo_type="dataset", commit_message="Save Forge training result",
        )


if __name__ == "__main__":
    main()
