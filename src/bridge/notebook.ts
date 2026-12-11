import audioRuntime from '../audio/forge_spectrum.py?raw';
import textRuntime from '../text/forge_minilm.py?raw';
import runner from './train.py?raw';

const destination = 'forge-run.forge-result';
const dependencies = 'numpy pillow onnxruntime tokenizers';
const lines = (source: string) => source.match(/[^\n]*\n|[^\n]+$/g) ?? [];

const markdown = (source: string) => ({ cell_type: 'markdown', metadata: {}, source: lines(source) });
const code = (source: string) => ({ cell_type: 'code', execution_count: null, metadata: {}, outputs: [], source: lines(source) });
const writeRunner = [
  `(runner_dir / "forge_spectrum.py").write_text(${JSON.stringify(audioRuntime)}, encoding="utf-8")`,
  `(runner_dir / "forge_minilm.py").write_text(${JSON.stringify(textRuntime)}, encoding="utf-8")`,
  `(runner_dir / "train_forge.py").write_text(${JSON.stringify(runner)}, encoding="utf-8")`,
];

export function colabNotebook() {
  const notebook = {
    nbformat: 4, nbformat_minor: 0,
    metadata: {
      colab: { name: 'Forge Compute Bridge', provenance: [] },
      accelerator: 'GPU',
      kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' },
      language_info: { name: 'python' },
    },
    cells: [
      markdown('# Forge Compute Bridge\n\nRun each cell in order. The upload cell opens a chooser for the `.forge-job` file you downloaded. Google Colab will receive the training and validation examples in that file. Choose a GPU runtime for CUDA, or keep CPU selected when a GPU is unavailable. The final cell downloads a `.forge-result` file for import in Forge.\n'),
      code(`%pip install -q ${dependencies}\n`),
      code([
        'from pathlib import Path', 'from google.colab import files', '',
        'uploaded = files.upload()',
        'if len(uploaded) != 1 or not next(iter(uploaded)).endswith(".forge-job"):',
        '    raise ValueError("Choose one Forge .forge-job package.")',
        'job_path = Path("project.forge-job")',
        'job_path.write_bytes(next(iter(uploaded.values())))',
        'del uploaded',
      ].join('\n')),
      code([
        'import subprocess', 'import sys',
        'runner_dir = Path(".")', ...writeRunner,
        `subprocess.run([sys.executable, "train_forge.py", str(job_path), "--output", "${destination}"], check=True)`,
      ].join('\n')),
      code(`files.download("${destination}")\n`),
    ],
  };
  return JSON.stringify(notebook, null, 2);
}

export function kaggleNotebook(jobName: string, archiveName: string) {
  return JSON.stringify({
    nbformat: 4, nbformat_minor: 0,
    metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' } },
    cells: [
      markdown('# Forge Compute Bridge on Kaggle\n\nImport this notebook into Kaggle. Upload the training package as a private dataset and attach it with Add Input. The dataset contains your training and validation examples. Select an accelerator if available, and allow notebook internet access if dependencies need to be installed. Run the cells in order. Download forge-run.forge-result from the notebook output and import it in Forge.\n'),
      code(`%pip install -q ${dependencies}\n`),
      code([
        'import os', 'import shutil', 'import subprocess', 'import sys', 'from pathlib import Path',
        'from tempfile import TemporaryDirectory', 'from zipfile import ZipFile',
        'input_root = Path(os.environ.get("FORGE_KAGGLE_INPUT", "/kaggle/input"))',
        'output_dir = Path(os.environ.get("FORGE_KAGGLE_WORKING", "/kaggle/working"))',
        `job_name = ${JSON.stringify(jobName)}`, `archive_name = ${JSON.stringify(archiveName)}`,
        'matches = [*input_root.rglob(job_name), *input_root.rglob(archive_name)]',
        'matches = [path for path in matches if path.is_file()]',
        'if len(matches) != 1:',
        '    raise ValueError(f"Attach one private dataset containing {job_name} or {archive_name}. Found {len(matches)} matches.")',
        'scratch = TemporaryDirectory()',
        'runner_dir = Path(scratch.name)',
        'job_path = matches[0]',
        'if job_path.name == archive_name:',
        '    with ZipFile(job_path) as archive:',
        '        if archive.getinfo(job_name).file_size > 512 * 1024 * 1024:',
        '            raise ValueError("The Forge job exceeds the notebook size limit.")',
        '        job_path = runner_dir / job_name',
        '        with archive.open(job_name) as source, job_path.open("wb") as target:',
        '            shutil.copyfileobj(source, target)',
      ].join('\n')),
      code([
        ...writeRunner, 'output_dir.mkdir(parents=True, exist_ok=True)',
        `result = output_dir / "${destination}"`,
        'subprocess.run([sys.executable, str(runner_dir / "train_forge.py"), str(job_path), "--output", str(result)], check=True)',
        'print(f"Download {result.name} from the notebook output.")',
      ].join('\n')),
    ],
  }, null, 2);
}

export { runner as bridgeRunner };
export const bridgeRequirements = `torch\n${dependencies.replaceAll(' ', '\n')}\n`;
