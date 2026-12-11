// One same-padded 3x3 convolution, ReLU, mean pooling and a linear classifier.
// The host replaces these constants before creating the pipeline.
const SIDE = __SIDE__u;
const BATCH = __BATCH__u;
const FILTERS = __FILTERS__u;
const CLASSES = __CLASSES__u;
const RATE = __RATE__;
const AREA = SIDE * SIDE;
const CONV_BIAS = 9u * FILTERS;
const HEAD = CONV_BIAS + FILTERS;
const HEAD_BIAS = HEAD + FILTERS * CLASSES;
const PARAMETERS = HEAD_BIAS + CLASSES;

@group(0) @binding(0) var<storage, read_write> params: array<f32>;
@group(0) @binding(1) var<storage, read> images: array<f32>;
@group(0) @binding(2) var<storage, read> labels: array<u32>;
@group(0) @binding(3) var<storage, read_write> activated: array<f32>;
@group(0) @binding(4) var<storage, read_write> pooled: array<f32>;
@group(0) @binding(5) var<storage, read_write> deltas: array<f32>;
@group(0) @binding(6) var<storage, read_write> gradients: array<f32>;
@group(0) @binding(7) var<storage, read_write> losses: array<f32>;

fn input_at(batch: u32, row: i32, col: i32) -> f32 {
  if (row < 0 || col < 0 || row >= i32(SIDE) || col >= i32(SIDE)) {
    return 0.0;
  }
  return images[(batch * SIDE + u32(row)) * SIDE + u32(col)];
}

@compute @workgroup_size(64)
fn convolve(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x;
  if (index >= BATCH * AREA * FILTERS) { return; }
  let pixel = index / FILTERS;
  let channel = index % FILTERS;
  let batch = pixel / AREA;
  let row = i32(pixel / SIDE % SIDE);
  let col = i32(pixel % SIDE);
  var value = params[CONV_BIAS + channel];
  for (var tap = 0u; tap < 9u; tap++) {
    value += params[tap * FILTERS + channel] * input_at(batch, row + i32(tap / 3u) - 1, col + i32(tap % 3u) - 1);
  }
  activated[index] = max(value, 0.0);
}

@compute @workgroup_size(64)
fn pool(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x;
  if (index >= BATCH * FILTERS) { return; }
  let batch = index / FILTERS;
  let channel = index % FILTERS;
  var value = 0.0;
  for (var pixel = 0u; pixel < AREA; pixel++) {
    value += activated[(batch * AREA + pixel) * FILTERS + channel];
  }
  pooled[index] = value / f32(AREA);
}

@compute @workgroup_size(64)
fn cross_entropy(@builtin(global_invocation_id) id: vec3<u32>) {
  let batch = id.x;
  if (batch >= BATCH) { return; }
  var logits: array<f32, CLASSES>;
  var offset = -3.402823e38;
  for (var label = 0u; label < CLASSES; label++) {
    var value = params[HEAD_BIAS + label];
    for (var channel = 0u; channel < FILTERS; channel++) {
      value += pooled[batch * FILTERS + channel] * params[HEAD + channel * CLASSES + label];
    }
    logits[label] = value;
    offset = max(offset, value);
  }
  var sum = 0.0;
  for (var label = 0u; label < CLASSES; label++) {
    sum += exp(logits[label] - offset);
  }
  losses[batch] = log(sum) - (logits[labels[batch]] - offset);
  for (var label = 0u; label < CLASSES; label++) {
    let expected = select(0.0, 1.0, label == labels[batch]);
    deltas[batch * CLASSES + label] = (exp(logits[label] - offset) / sum - expected) / f32(BATCH);
  }
}

@compute @workgroup_size(64)
fn differentiate(@builtin(global_invocation_id) id: vec3<u32>) {
  let index = id.x;
  if (index >= PARAMETERS) { return; }
  var gradient = 0.0;
  if (index >= HEAD_BIAS) {
    let label = index - HEAD_BIAS;
    for (var batch = 0u; batch < BATCH; batch++) { gradient += deltas[batch * CLASSES + label]; }
  } else if (index >= HEAD) {
    let channel = (index - HEAD) / CLASSES;
    let label = (index - HEAD) % CLASSES;
    for (var batch = 0u; batch < BATCH; batch++) { gradient += pooled[batch * FILTERS + channel] * deltas[batch * CLASSES + label]; }
  } else {
    let channel = index % FILTERS;
    let tap = index / FILTERS;
    for (var batch = 0u; batch < BATCH; batch++) {
      var chain = 0.0;
      for (var label = 0u; label < CLASSES; label++) {
        chain += deltas[batch * CLASSES + label] * params[HEAD + channel * CLASSES + label];
      }
      var sum = 0.0;
      for (var pixel = 0u; pixel < AREA; pixel++) {
        if (activated[(batch * AREA + pixel) * FILTERS + channel] > 0.0) {
          if (index < CONV_BIAS) {
            sum += input_at(batch, i32(pixel / SIDE) + i32(tap / 3u) - 1, i32(pixel % SIDE) + i32(tap % 3u) - 1);
          } else {
            sum += 1.0;
          }
        }
      }
      gradient += chain * sum / f32(AREA);
    }
  }
  gradients[index] = gradient;
}

@compute @workgroup_size(64)
fn update_weights(@builtin(global_invocation_id) id: vec3<u32>) {
  if (id.x < PARAMETERS) { params[id.x] -= RATE * gradients[id.x]; }
}
