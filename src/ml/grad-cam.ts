import { layers, tf } from './tensorflow';

export function gradCam(model: layers.LayersModel, input: tf.Tensor, classIndex: number) {
  const chain = model.layers.filter(layer => layer.getClassName() !== 'InputLayer');
  const convolution = chain.findLastIndex(layer => ['Conv2D', 'DepthwiseConv2D'].includes(layer.getClassName()));
  const head = chain.at(-1);
  if (convolution < 0 || head?.getClassName() !== 'Dense') throw new Error('This checkpoint has no compatible convolution and prediction head.');
  if (!Number.isInteger(classIndex) || classIndex < 0 || classIndex >= (model.outputs[0].shape.at(-1) ?? 0)) {
    throw new Error('Choose a valid class to explain.');
  }

  return tf.tidy(() => {
    const apply = (value: tf.Tensor, layer: (typeof chain)[number]) => layer.apply(value, { training: false }) as tf.Tensor;
    const activation = chain.slice(0, convolution + 1).reduce(apply, input) as tf.Tensor4D;
    const tail = chain.slice(convolution + 1, -1);
    const [kernel] = head.getWeights();
    const gradient = tf.grad(maps => {
      const features = tail.reduce(apply, maps) as tf.Tensor2D;
      // The class logit's bias is constant with respect to the activation maps.
      return tf.matMul(features, kernel.slice([0, classIndex], [-1, 1]) as tf.Tensor2D).sum();
    })(activation);
    const weights = gradient.mean([0, 1, 2]);
    const heat = activation.mul(weights).sum(-1).relu().squeeze([0]);
    return heat.div(heat.max().maximum(1e-12)) as tf.Tensor2D;
  });
}

