let savedModel = null;
let photoUrl = null;
const modelInput = document.getElementById('model');
const photoInput = document.getElementById('photo');
const preview = document.getElementById('preview');
const button = document.getElementById('predict');
const status = document.getElementById('status');
const result = document.getElementById('result');

function updateButton() {
  button.disabled = !savedModel || !photoUrl || !preview.complete || !preview.naturalWidth;
}

modelInput.addEventListener('change', async () => {
  savedModel = null;
  updateButton();
  try {
    if (!modelInput.files[0]) { status.textContent = 'No model loaded.'; return; }
    savedModel = JSON.parse(await modelInput.files[0].text());
    if (savedModel.format !== 'simple-cnn-v1' || !Array.isArray(savedModel.layers) || !Array.isArray(savedModel.labels)) {
      throw new Error('Wrong model file.');
    }
    status.textContent = 'Model loaded.';
  } catch (error) {
    savedModel = null;
    status.textContent = 'Could not read this model file.';
  }
  updateButton();
});

photoInput.addEventListener('change', () => {
  if (photoUrl) URL.revokeObjectURL(photoUrl);
  photoUrl = null;
  preview.hidden = true;
  result.textContent = '';
  if (photoInput.files[0]) {
    photoUrl = URL.createObjectURL(photoInput.files[0]);
    preview.src = photoUrl;
  }
  updateButton();
});
preview.addEventListener('load', () => { preview.hidden = false; updateButton(); });
preview.addEventListener('error', () => { photoUrl = null; result.textContent = 'Could not open this photo.'; updateButton(); });

function tensorFromWeight(weight) {
  const bytes = Uint8Array.from(atob(weight.data), c => c.charCodeAt(0));
  const view = new DataView(bytes.buffer);
  const values = new Float32Array(bytes.length / 4);
  for (let i = 0; i < values.length; i++) values[i] = view.getFloat32(i * 4, true);
  return tf.tensor(values, weight.shape, 'float32');
}

function activate(x, name) {
  if (name === 'relu') return tf.relu(x);
  if (name === 'softmax') return tf.softmax(x);
  if (name === 'linear') return x;
  throw new Error('Unsupported activation');
}

button.addEventListener('click', async () => {
  result.textContent = 'Predicting…';
  try {
    await tf.ready();
    const scores = tf.tidy(() => {
      let x = tf.image.resizeBilinear(tf.browser.fromPixels(preview), [128, 128], false, true).toFloat().expandDims(0);
      for (const layer of savedModel.layers) {
        const c = layer.config;
        const w = layer.weights.map(tensorFromWeight);
        if (layer.type === 'Rescaling') x = x.mul(c.scale).add(c.offset || 0);
        else if (layer.type === 'Conv2D') {
          x = tf.conv2d(x, w[0], c.strides, c.padding);
          if (c.use_bias) x = x.add(w[1]);
          x = activate(x, c.activation);
        } else if (layer.type === 'MaxPooling2D') x = tf.maxPool(x, c.pool_size, c.strides, c.padding);
        else if (layer.type === 'Flatten') x = x.reshape([1, -1]);
        else if (layer.type === 'Dense') {
          x = tf.matMul(x, w[0]);
          if (c.use_bias) x = x.add(w[1]);
          x = activate(x, c.activation);
        } else throw new Error('Unsupported layer: ' + layer.type);
      }
      return Array.from(x.dataSync());
    });
    const ranked = savedModel.labels.map((name, i) => ({name, score: scores[i]})).sort((a, b) => b.score - a.score);
    result.textContent = 'Prediction: ' + ranked[0].name + '\n' + ranked.map(v => v.name + ': ' + (v.score * 100).toFixed(1) + '%').join('\n');
  } catch (error) {
    result.textContent = 'Prediction failed: ' + error.message;
  }
});
