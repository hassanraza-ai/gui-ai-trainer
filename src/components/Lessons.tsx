import { useRef, useState } from 'react';
import { Modal } from '../App';
import { templates, type Template } from '../data/templates';

const lessons = [
  {
    id: 'classifier', title: 'Your first classifier', minutes: 5, template: 'shapes',
    steps: [
      'Open Shape sorter and inspect the labeled circles, squares, and triangles in Data.',
      'In Train, start a run. In Evaluate, use the confusion matrix to find which labels the model mixes up.',
      'In Play, upload a new shape. Try an unusual size or color and see how the probabilities change.',
    ],
    prompt: 'Which image best tests whether the model recognizes a new circle?',
    choices: ['A circle from training', 'A new circle drawn after training', 'A copy of a training image'],
    answer: 1, explanation: 'A new example checks whether the classifier can recognize the pattern outside its training data.',
  },
  {
    id: 'overfit', title: 'Why does my model overfit?', minutes: 10, template: 'textures',
    steps: [
      'Use the example below to look for the epoch when validation accuracy stops improving.',
      'Open Surface inspector, train a model, and compare its training and validation curves.',
      'Try a simpler model or add training examples, then compare the runs on the same validation split.',
    ],
    prompt: 'Which checkpoint should you choose using the example validation scores?',
    choices: ['Epoch 1', 'Epoch 3', 'Epoch 8'],
    answer: 1, explanation: 'At epoch 3 the validation score peaks. More training improves the fit on seen examples while accuracy falls on validation examples.',
  },
  {
    id: 'leakage', title: 'Data leakage', minutes: 5, template: 'flowers',
    steps: [
      'Open Flower classifier. Look for the split shown on each example in Data.',
      'Imagine taking ten photos of the same flower or recording its measurements twice. Keep related records together when assigning splits.',
      'Choose features and checkpoints using training and validation. Use the reserved test set once when reporting the final result.',
    ],
    prompt: 'How would you split repeated photos of individual flowers?',
    choices: ['Randomly distribute each photo', 'Put copies in validation', 'Assign all photos of a flower to one split'],
    answer: 2, explanation: 'Grouping by flower keeps the model from seeing the same subject during training and evaluation.',
  },
  {
    id: 'convolution', title: 'How a convolution sees', minutes: 10, template: 'shapes',
    steps: [
      'Switch between the kernels below. Both read the same patch, whose pixels brighten from left to right.',
      'Open Shape sorter and inspect a Convolution layer in Design. Change the filter count and watch the output shape change.',
      'Train the model, then inspect where it looks using the prediction overlay in Play.',
    ],
    prompt: 'Why use several kernels in a convolution layer?',
    choices: ['To respond to different patterns', 'To keep pixel values unchanged', 'To remove the need for labels'],
    answer: 0, explanation: 'Each learned kernel can respond to a different feature, such as an edge orientation or texture.',
  },
] as const;

function ConvolutionExample() {
  const [vertical, setVertical] = useState(true);
  const pixels = [0, 1, 2, 0, 1, 2, 0, 1, 2];
  const kernel = vertical ? [-1, 0, 1, -1, 0, 1, -1, 0, 1] : [-1, -1, -1, 0, 0, 0, 1, 1, 1];
  const matrices = [{ caption: 'Image patch', pixels }, { caption: 'Kernel weights', pixels: kernel }];
  const response = kernel.reduce((sum, weight, index) => sum + weight * pixels[index], 0);
  return <div className="form-stack">
    <label>Example kernel<select value={vertical ? 'vertical' : 'horizontal'} onChange={event => setVertical(event.target.value === 'vertical')}>
      <option value="vertical">Vertical edge</option><option value="horizontal">Horizontal edge</option>
    </select></label>
    <div className="lesson-matrices">{matrices.map(({ caption, pixels }) => (
      <table key={caption}><caption>{caption}</caption><tbody>{[0, 3, 6].map(start => (
        <tr key={start}>{pixels.slice(start, start + 3).map((value, index) => <td key={index}>{value}</td>)}</tr>
      ))}</tbody></table>
    ))}</div>
    <p role="status">Filter response <strong>{response}</strong></p>
  </div>;
}

export default function Lessons({ close, open }: { close: () => void; open: (template: Template) => void }) {
  const [lesson, setLesson] = useState<(typeof lessons)[number]>();
  const [choice, setChoice] = useState<number>();
  const heading = useRef<HTMLHeadingElement>(null);
  const first = useRef<HTMLButtonElement>(null);
  const template = templates.find(item => item.id === lesson?.template);
  function choose(next: typeof lesson) {
    setLesson(next);
    setChoice(undefined);
    requestAnimationFrame(() => (next ? heading.current : first.current)?.focus());
  }
  return <Modal title="Guided lessons" close={close}>
    {lesson ? <article className="flow-stack" aria-labelledby="lesson-title">
      <button className="button small" onClick={() => choose(undefined)}>All lessons</button>
      <h3 id="lesson-title" ref={heading} tabIndex={-1}>{lesson.title}</h3>
      <ol className="lesson-steps">{lesson.steps.map(step => <li key={step}>{step}</li>)}</ol>
      {lesson.id === 'overfit' && <table>
        <caption>Example learning curve</caption>
        <thead><tr><th scope="col">Epoch</th><th scope="col">Training accuracy</th><th scope="col">Validation accuracy</th></tr></thead>
        <tbody><tr><th scope="row">1</th><td>68%</td><td>65%</td></tr><tr><th scope="row">3</th><td>88%</td><td>82%</td></tr><tr><th scope="row">8</th><td>99%</td><td>70%</td></tr></tbody>
      </table>}
      {lesson.id === 'convolution' && <ConvolutionExample />}
      <fieldset className="lesson-quiz">
        <legend>{lesson.prompt}</legend>
        {lesson.choices.map((answer, index) => <label key={answer}>
          <input name="lesson-answer" type="radio" checked={choice === index} onChange={() => setChoice(index)} /> {answer}
        </label>)}
      </fieldset>
      {choice !== undefined && <p role="status">{choice === lesson.answer ? lesson.explanation : 'Try another answer.'}</p>}
      {template && <div><button className="button primary" onClick={() => open(template)}>Open {template.name}</button></div>}
    </article> : <div className="form-stack lesson-list">
      {lessons.map((item, index) => <button className="button" ref={index === 0 ? first : undefined} key={item.id} onClick={() => choose(item)}>
        <span>{item.title}</span><span className="muted">{item.minutes} min</span>
      </button>)}
    </div>}
  </Modal>;
}
