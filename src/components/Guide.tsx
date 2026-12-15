import { useEffect, useState } from 'react';
import { ArrowRight, CheckCircle2, Circle, X } from 'lucide-react';
import { definitions } from '../data/glossary';
import { modeLabels, type Mode, type Project } from '../domain';

export function Guide({ project, show, dismiss }: { project: Project; show: (mode: Mode) => void; dismiss: () => void }) {
  const [expanded, setExpanded] = useState(true);
  const trained = project.runs.some(run => run.checkpoint !== undefined);
  const tasks: Array<{ mode: Mode; text: string; finished: boolean }> = [
    { mode: 'data', text: 'Add examples', finished: project.samples.length > 0 },
    { mode: 'design', text: 'Review the model', finished: Boolean(project.modelReviewed) || trained },
    { mode: 'train', text: 'Train a model', finished: trained },
    { mode: 'play', text: 'Try a prediction', finished: Boolean(project.played) || project.tests.length > 0 },
    { mode: 'ship', text: 'Export weights', finished: Boolean(project.shipped) },
  ];
  const finished = tasks.filter(item => item.finished).length;
  useEffect(() => {
    if (finished === tasks.length) setExpanded(false);
  }, [finished, tasks.length]);
  return <section className="guide panel" aria-label="First model checklist">
    <div className="section-title">
      <button className="button ghost" aria-expanded={expanded} onClick={() => setExpanded(current => !current)}>First model checklist <span className="tag">{finished}/{tasks.length}</span></button>
      <button className="icon-button" aria-label="Dismiss checklist" onClick={dismiss}><X size={16} /></button>
    </div>
    {expanded && <ol>{tasks.map(item => <li key={item.mode}>
      <button onClick={() => show(item.mode)} aria-label={`${item.text}. ${item.finished ? 'Done' : 'Open ' + modeLabels[item.mode]}`}>
        {item.finished ? <CheckCircle2 size={16} className="positive" /> : <Circle size={16} />}<span>{item.text}</span><ArrowRight size={13} />
      </button>
    </li>)}</ol>}
  </section>;
}

export const helpPages = {
  guide: {
    title: 'Forge guide',
    description: 'Train and export a model in your browser.',
    sections: [
      ['Start', 'Choose a sample project or start with a blank project. Sample data is generated locally.'],
      ['Data', 'Import labeled folders, ZIP archives, webcam frames, or a CSV. Review the labels, create training and validation splits, and reserve a test split before training.'],
      ['Design and Train', 'Choose a preset or edit the layer stack. Start a run and watch the learning curves. Forge keeps each run’s latest checkpoint and three best checkpoints.'],
      ['Evaluate and Play', 'Check the confusion matrix or residuals. Try a camera frame, an uploaded image, or editable table features. Save examples to compare model versions.'],
      ['Ship', 'Download model files, a project backup, or a recipe link that includes project settings and labels.'],
    ],
  },
  glossary: {
    title: 'Glossary',
    description: 'Terms used when designing, training, and evaluating a Forge model.',
    sections: Object.entries(definitions),
  },
  privacy: {
    title: 'Privacy',
    description: 'How Forge handles workspace data.',
    sections: [
      ['Local workspace', 'Projects, images, table rows, and checkpoints are stored in the current browser profile. The local workflow trains on this device and creates backups here.'],
      ['Hosted analytics', 'Forge is for adults aged 18 and over. The GitHub Pages site uses Google Analytics for visits and Microsoft Clarity for masked replays and heatmaps. Advertising is disabled. Use Privacy & analytics in Settings to turn both services off in this browser.'],
      ['Network access', 'The site host receives normal requests for application files. Image URLs and dataset imports contact their hosts. When you choose a remote training or publishing option, Forge shows what data or artifacts the provider will receive. Shared recipes reveal their settings and label names to recipients.'],
      ['Permissions and retention', 'Camera and microphone access starts when you use the corresponding capture or live prediction tool. Deleting a project removes its local record and checkpoints. Clearing site data removes the remaining local workspace and cached application files.'],
    ],
  },
  terms: {
    title: 'Terms of use',
    description: 'Conditions for using the Forge workspace.',
    sections: [
      ['Use of the software', 'Forge is available under the Apache License 2.0. The license describes the applicable permissions and warranty disclaimer. Keep a local backup of any project you need to retain.'],
      ['Data and models', 'Use data you have permission to process and distribute. Review results, test on representative examples, and document limitations before sharing a trained model.'],
    ],
  },
} as const;
