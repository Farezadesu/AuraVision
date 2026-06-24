import { tf, blazeface } from './tfGlobals';

// Warm, cozy emotion configurations for matching WebGL aura colors and emojis
export const EMOTIONS_CONFIG = {
  happy: {
    label: 'Happy',
    emoji: '☀️',
    color: [0.96, 0.77, 0.41],
    hex: '#F5C469',
    desc: 'A warm golden glow is rising around you, bright and cheerful.'
  },
  sad: {
    label: 'Sad',
    emoji: '🌧️',
    color: [0.54, 0.67, 0.79],
    hex: '#8BAAC9',
    desc: 'A gentle, quiet blue mist. Take your time, cozy up and rest.'
  },
  angry: {
    label: 'Angry',
    emoji: '🔥',
    color: [0.91, 0.51, 0.45],
    hex: '#E88274',
    desc: 'A crackling hearth-fire glow. Take a slow, warm deep breath.'
  },
  surprise: {
    label: 'Surprise',
    emoji: '✨',
    color: [0.89, 0.61, 0.66],
    hex: '#E29CA9',
    desc: 'Playful peach sparks are dancing! What a magical moment.'
  },
  fear: {
    label: 'Fear',
    emoji: '🌙',
    color: [0.70, 0.63, 0.79],
    hex: '#B3A1C9',
    desc: 'Flickering lavender starlight. You are safe in this cozy space.'
  },
  neutral: {
    label: 'Neutral',
    emoji: '🍃',
    color: [0.61, 0.77, 0.67],
    hex: '#9BC4AC',
    desc: 'A calm, steady breeze of sage green. Peaceful and grounded.'
  }
};

// Default classes matching the pre-trained model
export const DEFAULT_CLASSES = ['angry', 'fear', 'happy', 'sad', 'surprise'];

let faceDetector = null;
let emotionModel = null;
let customModel = null;
let activeModelType = 'pretrained';
let customClasses = [...DEFAULT_CLASSES];

/**
 * Initializes TensorFlow.js and sets up the WebGL backend
 */
export async function initializeTf() {
  console.log('Setting up TensorFlow.js...');
  await tf.setBackend('webgl');
  await tf.ready();
  console.log('TensorFlow.js ready on backend:', tf.getBackend());
}

/**
 * Loads the BlazeFace face detector model
 */
export async function loadFaceDetector() {
  if (!faceDetector) {
    console.log('Loading BlazeFace detector...');
    faceDetector = await blazeface.load();
    console.log('BlazeFace detector loaded.');
  }
  return faceDetector;
}

/**
 * Builds a lightweight demo CNN model in-browser with random weights.
 */
function buildDemoModel() {
  console.log('Building demo emotion model in-browser (random weights)...');
  const model = tf.sequential();

  model.add(tf.layers.conv2d({ inputShape: [128, 128, 1], filters: 32, kernelSize: 3, padding: 'same', activation: 'relu' }));
  model.add(tf.layers.maxPooling2d({ poolSize: [2, 2] }));
  model.add(tf.layers.dropout({ rate: 0.2 }));

  model.add(tf.layers.conv2d({ filters: 64, kernelSize: 3, padding: 'same', activation: 'relu' }));
  model.add(tf.layers.maxPooling2d({ poolSize: [2, 2] }));
  model.add(tf.layers.dropout({ rate: 0.25 }));

  model.add(tf.layers.conv2d({ filters: 128, kernelSize: 3, padding: 'same', activation: 'relu' }));
  model.add(tf.layers.maxPooling2d({ poolSize: [2, 2] }));
  model.add(tf.layers.dropout({ rate: 0.3 }));

  model.add(tf.layers.flatten());
  model.add(tf.layers.dense({ units: 128, activation: 'relu' }));
  model.add(tf.layers.dropout({ rate: 0.4 }));
  model.add(tf.layers.dense({ units: DEFAULT_CLASSES.length, activation: 'softmax' }));

  tf.tidy(() => {
    model.predict(tf.zeros([1, 128, 128, 1]));
  });

  console.log('Demo model ready. Replace with a trained model for accurate predictions.');
  return model;
}

/**
 * Loads the pre-trained emotion model, or falls back to an in-browser demo model.
 */
export async function loadPretrainedModel() {
  if (!emotionModel) {
    try {
      console.log('Trying to load pre-trained emotion model...');
      emotionModel = await tf.loadLayersModel('/models/pretrained_emotion/model.json');
      console.log('Pre-trained emotion model loaded from disk.');
      tf.tidy(() => {
        emotionModel.predict(tf.zeros([1, 128, 128, 1]));
      });
    } catch (err) {
      console.warn('Pre-trained model not found, building demo model instead.', err.message);
      emotionModel = buildDemoModel();
    }
  }
  return emotionModel;
}

/**
 * Loads the user's custom trained model from the public directory if available
 */
export async function loadCustomModel() {
  try {
    console.log('Attempting to load custom emotion model...');
    customModel = await tf.loadLayersModel('/models/custom_emotion/model.json');
    
    try {
      const response = await fetch('/models/custom_emotion/model_metadata.json');
      if (response.ok) {
        const metadata = await response.json();
        if (metadata.classes) {
          customClasses = metadata.classes;
        }
      }
    } catch (metaErr) {
      customClasses = [...DEFAULT_CLASSES];
    }
    
    tf.tidy(() => {
      customModel.predict(tf.zeros([1, 128, 128, 1]));
    });
    
    return customModel;
  } catch (err) {
    console.error('Failed to load custom model.', err);
    throw err;
  }
}

export function setModelType(type) {
  if (type === 'custom' && !customModel) {
    throw new Error('Custom model not loaded yet.');
  }
  activeModelType = type;
}

export function getActiveModelType() {
  return activeModelType;
}

export function getActiveClasses() {
  return activeModelType === 'pretrained' ? DEFAULT_CLASSES : customClasses;
}

/**
 * Preprocesses a cropped face region and runs emotion prediction
 */
export async function predictEmotion(croppedFaceCanvas) {
  const model = activeModelType === 'pretrained' ? emotionModel : customModel;
  const classes = activeModelType === 'pretrained' ? DEFAULT_CLASSES : customClasses;
  
  if (!model) return null;
  
  return tf.tidy(() => {
    let tensor = tf.browser.fromPixels(croppedFaceCanvas);
    tensor = tensor.mean(2).expandDims(-1);
    const normalized = tensor.toFloat().div(255.0);
    const inputBatch = normalized.expandDims(0);
    const predictions = model.predict(inputBatch);
    const probabilities = predictions.dataSync();
    
    const results = {};
    let maxProb = -1;
    let primary = 'neutral';
    
    classes.forEach((className, idx) => {
      const prob = probabilities[idx] || 0;
      results[className] = prob;
      if (prob > maxProb) {
        maxProb = prob;
        primary = className;
      }
    });
    
    if (maxProb < 0.25) primary = 'neutral';
    
    return {
      probabilities: results,
      primaryEmotion: primary,
      confidence: maxProb
    };
  });
}
