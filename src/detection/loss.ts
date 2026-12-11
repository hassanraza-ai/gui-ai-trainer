import * as tf from '@tensorflow/tfjs';
import { detectionFields, detectorAnchors, detectorGrid } from './encoding';

export function detectionLoss(classes: number) {
  const fields = detectionFields(classes);
  const count = detectorGrid ** 2 * detectorAnchors;
  return function detectionObjective(target: tf.Tensor, logits: tf.Tensor) {
    return tf.tidy(() => {
      const truth = target.reshape([-1, count, fields]);
      const prediction = logits.reshape([-1, count, fields]);
      const present = truth.slice([0, 0, 0], [-1, -1, 1]);
      const objectness = prediction.slice([0, 0, 0], [-1, -1, 1]);
      const positives = present.sum().maximum(1);
      const background = tf.onesLike(present).sub(present);
      const negatives = background.sum().maximum(1);
      const confidence = tf.softplus(objectness).sub(present.mul(objectness));
      const objectLoss = confidence.mul(present).sum().div(positives).add(confidence.mul(background).sum().div(negatives).mul(0.5));
      const boxes = prediction.slice([0, 0, 1], [-1, -1, 4]).sigmoid();
      const boxLoss = boxes.sub(truth.slice([0, 0, 1], [-1, -1, 4])).square().mul(present).sum().div(positives);
      const labels = truth.slice([0, 0, 5], [-1, -1, classes]);
      const classLogits = prediction.slice([0, 0, 5], [-1, -1, classes]);
      const classLoss = tf.softplus(classLogits).sub(labels.mul(classLogits)).mul(present).sum().div(positives.mul(classes));
      return objectLoss.add(boxLoss.mul(5)).add(classLoss);
    });
  };
}
