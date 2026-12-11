import audioRuntime from '../audio/forge_spectrum.py?raw';
import textRuntime from '../text/forge_minilm.py?raw';
import runner from './train.py?raw';

const destination = 'forge-run.forge-result';
const dependencies = 'numpy pillow onnxruntime tokenizers';
const lines = (source: string) => source.match(/[^\n]*\n|[^\n]+$/g) ?? [];

export function colabNotebook() {
  const markdown = (source: string) => ({ cell_type: 'markdown', metadata: {}, source: lines(source) });
  const code = (source: string) => ({ cell_type: 'code', execution_count: null, metadata: {}, outputs: [], source: lines(source) });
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
        `Path("forge_spectrum.py").write_text(${JSON.stringify(audioRuntime)}, encoding="utf-8")`,
        `Path("forge_minilm.py").write_text(${JSON.stringify(textRuntime)}, encoding="utf-8")`,
        `Path("train_forge.py").write_text(${JSON.stringify(runner)}, encoding="utf-8")`,
        `subprocess.run([sys.executable, "train_forge.py", str(job_path), "--output", "${destination}"], check=True)`,
      ].join('\n')),
      code(`files.download("${destination}")\n`),
    ],
  };
  return JSON.stringify(notebook, null, 2);
}

export { runner as bridgeRunner };
export const bridgeRequirements = `torch\n${dependencies.replaceAll(' ', '\n')}\n`;
