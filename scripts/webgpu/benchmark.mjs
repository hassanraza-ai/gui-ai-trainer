import * as tf from './tf-runtime.mjs';

const configuration = { side: 16, batch: 8, filters: 4, classes: 3, rate: 0.05, steps: 20 };
const { side, batch, filters, classes, rate, steps } = configuration;
const elements = 10 * filters + filters * classes + classes;
const labels = Uint32Array.from({ length: batch }, (_, index) => index % classes);
const images = Float32Array.from({ length: side * side * batch }, (_, index) => Math.sin(index * 1.727 + 0.2) * 0.5 + 0.5);
const weights = Float32Array.from({ length: elements }, (_, index) => Math.sin(index * 3.733 + 0.9) * 0.24);

async function tensorFlow(backend) {
  if (!await tf.setBackend(backend)) throw new Error(`TensorFlow.js ${backend} is unavailable.`);
  const x = tf.tensor4d(images, [batch, side, side, 1]);
  const target = tf.tidy(() => tf.oneHot(tf.tensor1d(Int32Array.from(labels), 'int32'), classes));
  const model = tf.tidy(() => [
    tf.variable(tf.tensor4d(weights.slice(0, 9 * filters), [3, 3, 1, filters])),
    tf.variable(tf.tensor1d(weights.slice(9 * filters, 10 * filters))),
    tf.variable(tf.tensor2d(weights.slice(10 * filters, -classes), [filters, classes])),
    tf.variable(tf.tensor1d(weights.slice(-classes))),
  ]);
  const optimizer = tf.train.sgd(rate);
  const objective = () => tf.tidy(() => {
    const [kernel, bias, head, intercept] = model;
    const pooled = tf.conv2d(x, kernel, 1, 'same').add(bias).relu().mean([1, 2]);
    return tf.losses.softmaxCrossEntropy(target, pooled.matMul(head).add(intercept));
  });
  try {
    const first = tf.variableGrads(objective, model);
    const loss = (await first.value.data())[0];
    const gradients = (await Promise.all(model.map(item => first.grads[item.name].data()))).flatMap(item => Array.from(item));
    tf.dispose([first.value, ...Object.values(first.grads)]);
    const start = performance.now();
    for (let index = 0; index < steps; index++) optimizer.minimize(objective, false, model);
    const final = objective();
    const lastLoss = (await final.data())[0];
    final.dispose();
    return { loss, gradients, lastLoss, millisecondsPerStep: (performance.now() - start) / steps };
  } finally { tf.dispose([x, target, ...model]); optimizer.dispose(); }
}

async function nativeTraining() {
  const adapter = await navigator.gpu?.requestAdapter();
  if (!adapter) return { unavailable: 'The browser did not provide a WebGPU adapter.' };
  const device = await adapter.requestDevice();
  const allBuffers = [];
  const shader = (await (await fetch('tiny-cnn.wgsl')).text()).replace(/__(\w+)__/g, (_, name) => configuration[name.toLowerCase()]);
  function buffer(length, type, data) {
    const result = device.createBuffer({ size: length * 4, usage: type });
    allBuffers.push(result);
    if (data) device.queue.writeBuffer(result, 0, data);
    return result;
  }
  const storage = GPUBufferUsage.STORAGE;
  try {
    const buffers = [
      buffer(elements, storage | GPUBufferUsage.COPY_DST, weights),
      buffer(images.length, storage | GPUBufferUsage.COPY_DST, images),
      buffer(labels.length, storage | GPUBufferUsage.COPY_DST, labels),
      buffer(batch * side * side * filters, storage),
      buffer(batch * filters, storage),
      buffer(batch * classes, storage),
      buffer(elements, storage | GPUBufferUsage.COPY_SRC),
      buffer(batch, storage | GPUBufferUsage.COPY_SRC),
    ];
    const read = buffer(elements + batch, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST);
    const layout = device.createBindGroupLayout({ entries: buffers.map((_source, binding) => ({
      binding, visibility: GPUShaderStage.COMPUTE, buffer: { type: [1, 2].includes(binding) ? 'read-only-storage' : 'storage' },
    })) });
    const bindGroup = device.createBindGroup({ layout, entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const module = device.createShaderModule({ code: shader });
    const messages = (await module.getCompilationInfo()).messages.filter(message => message.type === 'error');
    if (messages.length) throw new Error(messages.map(message => `Line ${message.lineNum} ${message.message}`).join('\n'));
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const pipelines = await Promise.all(['convolve', 'pool', 'cross_entropy', 'differentiate', 'update_weights'].map(entryPoint =>
      device.createComputePipelineAsync({ layout: pipelineLayout, compute: { module, entryPoint } })));
    const sizes = [batch * side * side * filters, batch * filters, batch, elements, elements];
    function dispatch(encoder, update) {
      for (const [index, pipeline] of pipelines.entries()) {
        if (!update && index === 4) break;
        const pass = encoder.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(Math.ceil(sizes[index] / 64));
        pass.end();
      }
    }
    async function sample() {
      const encoder = device.createCommandEncoder();
      dispatch(encoder, false);
      encoder.copyBufferToBuffer(buffers[6], 0, read, 0, 4 * elements);
      encoder.copyBufferToBuffer(buffers[7], 0, read, 4 * elements, 4 * batch);
      device.queue.submit([encoder.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const data = new Float32Array(read.getMappedRange()).slice();
      read.unmap();
      return { gradients: Array.from(data.slice(0, elements)), loss: data.slice(elements).reduce((a, b) => a + b, 0) / batch };
    }
    const first = await sample();
    const start = performance.now();
    const encoder = device.createCommandEncoder();
    for (let index = 0; index < steps; index++) dispatch(encoder, true);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    const millisecondsPerStep = (performance.now() - start) / steps;
    const last = await sample();
    const info = adapter.info;
    return { adapter: { vendor: info.vendor, architecture: info.architecture, description: info.description, isFallback: info.isFallbackAdapter },
      ...first, lastLoss: last.loss, millisecondsPerStep };
  } finally {
    allBuffers.forEach(item => item.destroy());
    device.destroy();
  }
}

window.forgeWebGPU = async () => {
  const native = await nativeTraining();
  const cpu = await tensorFlow('cpu');
  const webgl = await tensorFlow('webgl').catch(error => ({ unavailable: error.message }));
  return { browser: navigator.userAgent, configuration, labels: Array.from(labels), images: Array.from(images), weights: Array.from(weights), native, cpu, webgl };
};
