import { useState } from 'react';
import { Modal } from '../App';
import { applyAnnotation, type ReviewAnnotation, type ReviewSample } from '../data/dataset-review';
import type { BoxAnnotation, Label, Sample } from '../domain';
import { BoxEditor } from './BoxEditor';
import { PoseEditor } from './PoseEditor';
import { RegionEditor } from './RegionEditor';

export default function SharedSpatialReview({ shared, local, labels, kind, readOnly, busy, problem, close, save }: {
  shared: ReviewSample; local: Sample; labels: Label[]; kind: ReviewAnnotation['kind']; readOnly: boolean;
  busy: boolean; problem: string; close: () => void; save: (annotation: ReviewAnnotation) => void;
}) {
  const [draft, setDraft] = useState<ReviewAnnotation>();
  const [clipboard, setClipboard] = useState<BoxAnnotation[]>();
  const annotation = draft ?? shared.annotation;
  const image = { ...local, boxes: undefined, regions: undefined, keypoints: undefined };
  const sample = annotation ? applyAnnotation(image, annotation) : image;
  return <Modal title={`Shared annotations · ${shared.name}`} close={close}>
    <fieldset className="layer-fieldset form-stack" disabled={busy} aria-label="Shared annotation tools">
      {kind === 'boxes' && <BoxEditor sample={sample} labels={labels} readOnly={readOnly} clipboard={clipboard} copy={setClipboard}
        save={items => setDraft({ kind: 'boxes', items })} />}
      {kind === 'regions' && <RegionEditor sample={sample} labels={labels} readOnly={readOnly}
        save={items => setDraft({ kind: 'regions', items })} />}
      {kind === 'keypoints' && <PoseEditor sample={sample} labels={labels} readOnly={readOnly}
        save={items => setDraft({ kind: 'keypoints', items })} />}
      {readOnly ? <p>Viewer access</p> : <div className="row-actions">
        <button className="button primary" disabled={!draft} onClick={() => { if (draft) save(draft); }}>Save shared annotations</button>
        <button className="button" onClick={close}>Close editor</button>
      </div>}
      {problem && <p role="alert" className="negative">{problem}</p>}
    </fieldset>
  </Modal>;
}
