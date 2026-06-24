import React, { useEffect, useState, useRef } from 'react';
import Header from './components/Header';
import WebcamStream from './components/WebcamStream';
import Telemetry from './components/Telemetry';
import TrainingLab from './components/TrainingLab';
import { initializeTf, loadPretrainedModel, setModelType, getActiveModelType } from './utils/emotionClassifier';
import { tf } from './utils/tfGlobals';

export default function App() {
  const [tfStatus, setTfStatus] = useState('initializing'); // 'initializing' | 'loading_models' | 'ready' | 'error'
  const [currentEmotion, setCurrentEmotion] = useState('neutral');
  const [probabilities, setProbabilities] = useState(null);
  const [inferenceTime, setInferenceTime] = useState(null);
  const [fps, setFps] = useState(30);
  const [faceBox, setFaceBox] = useState(null);
  
  // Model swapping states
  const [activeModelType, setActiveModelTypeState] = useState('pretrained');
  const [featureExtractor, setFeatureExtractor] = useState(null);
  const [customModel, setCustomModel] = useState(null);
  const [customClasses, setCustomClasses] = useState([]);

  const webcamRef = useRef(null);
  const fpsTracker = useRef({ frames: 0, lastTime: performance.now() });

  // Initialize TF.js and Pre-trained Model
  useEffect(() => {
    async function setupApp() {
      try {
        setTfStatus('initializing');
        await initializeTf();
        
        setTfStatus('loading_models');
        const mainModel = await loadPretrainedModel();
        
        // Extract the 128-dimensional dense layer for the in-browser custom training.
        // Walk backwards through layers to find the Dense(128) embedding layer,
        // skipping Dropout/BatchNorm layers that may sit between Dense and Softmax.
        let embeddingLayer = null;
        for (let i = mainModel.layers.length - 1; i >= 0; i--) {
          const layer = mainModel.layers[i];
          if (layer.getClassName() === 'Dense' && layer.units === 128) {
            embeddingLayer = layer;
            break;
          }
        }
        if (!embeddingLayer) {
          // Fallback: use the third-to-last layer
          embeddingLayer = mainModel.layers[mainModel.layers.length - 3];
        }
        const extractor = tf.model({
          inputs: mainModel.inputs,
          outputs: embeddingLayer.output
        });
        setFeatureExtractor(extractor);
        
        setTfStatus('ready');
      } catch (err) {
        console.error('Application initialization failed:', err);
        setTfStatus('error');
      }
    }
    
    setupApp();
  }, []);

  // Update FPS in the loop
  const handleEmotionPredicted = (primary, probs, latency) => {
    setCurrentEmotion(primary);
    setProbabilities(probs);
    setInferenceTime(latency);
    
    // FPS tracking
    const tracker = fpsTracker.current;
    tracker.frames++;
    const now = performance.now();
    const elapsed = now - tracker.lastTime;
    
    if (elapsed >= 1000) {
      setFps(Math.round((tracker.frames * 1000) / elapsed));
      tracker.frames = 0;
      tracker.lastTime = now;
    }
  };

  const handleFaceBoxDetected = (box) => {
    setFaceBox(box);
  };

  // Callback when user trains their custom brain in the training lab
  const handleCustomModelTrained = (trainedModel, classes) => {
    setCustomModel(trainedModel);
    setCustomClasses(classes);
  };

  // Toggle between pre-trained and custom models
  const handleToggleModelType = (useCustom) => {
    if (useCustom && customModel) {
      // Configure our classification module to use custom model
      // We will handle the prediction in-app by running the custom model on features
      // but let's update the active status
      setActiveModelTypeState('custom');
    } else {
      setModelType('pretrained');
      setActiveModelTypeState('pretrained');
    }
  };

  // Wrapper prediction if custom model is active
  const handlePredictionIntercept = async (primary, probs, latency) => {
    if (activeModelType === 'custom' && customModel && featureExtractor && webcamRef.current) {
      // If custom model is active, the prediction will be overridden
      // The WebcamStream runs the standard predictEmotion, but we intercept it here 
      // or we can run the custom prediction directly inside this function
      try {
        const customResult = tf.tidy(() => {
          const video = webcamRef.current;
          let cropped;
          if (faceBox) {
            const tensor = tf.browser.fromPixels(video);
            const [h, w] = [tensor.shape[0], tensor.shape[1]];
            const y1 = Math.max(0, Math.floor(faceBox.y * h));
            const x1 = Math.max(0, Math.floor(faceBox.x * w));
            const boxH = Math.min(h - y1, Math.floor(faceBox.height * h));
            const boxW = Math.min(w - x1, Math.floor(faceBox.width * w));
            
            if (boxH > 10 && boxW > 10) {
              cropped = tf.image.cropAndResize(
                tensor.expandDims(0),
                [[faceBox.y, faceBox.x, faceBox.y + faceBox.height, faceBox.x + faceBox.width]],
                [0],
                [128, 128]
              ).squeeze(0);
            } else {
              cropped = tf.image.resizeBilinear(tensor, [128, 128]);
            }
          } else {
            const tensor = tf.browser.fromPixels(video);
            cropped = tf.image.resizeBilinear(tensor, [128, 128]);
          }
          
          const gray = cropped.mean(2).expandDims(-1);
          const normalized = gray.toFloat().div(255.0).expandDims(0);
          
          // Get embedding
          const embedding = featureExtractor.predict(normalized);
          
          // Predict using custom brain
          const predictions = customModel.predict(embedding);
          const probabilities = predictions.dataSync();
          
          return {
            probabilities,
            classes: customClasses
          };
        });
        
        // Map custom probabilities
        const customProbs = {};
        let maxProb = -1;
        let primaryCustom = 'neutral';
        
        customResult.classes.forEach((c, idx) => {
          const p = customResult.probabilities[idx] || 0;
          customProbs[c] = p;
          if (p > maxProb) {
            maxProb = p;
            primaryCustom = c;
          }
        });

        // Map custom primary emotion to compatible cozy color configuration keys
        // We will map 'Sunny Smile' to 'happy', 'Cozy Pondering' to 'sad', 'Warm Relaxed' to 'neutral'
        let colorKey = 'neutral';
        if (primaryCustom === 'Sunny Smile') colorKey = 'happy';
        else if (primaryCustom === 'Cozy Pondering') colorKey = 'sad';
        else if (primaryCustom === 'Warm Relaxed') colorKey = 'neutral';
        
        handleEmotionPredicted(colorKey, customProbs, latency);
      } catch (err) {
        console.error('Error running custom prediction:', err);
      }
    } else {
      // Default: run pre-trained
      handleEmotionPredicted(primary, probs, latency);
    }
  };

  return (
    <div className="app-container">
      {/* Cozy Cafe Header */}
      <Header status={tfStatus} />
      
      {/* Main Dashboard Layout */}
      <main className="dashboard-grid">
        {/* Left Column: Webcam & Custom Training */}
        <div style={{ display: 'flex', flexDirection: 'column' }}>
          <WebcamStream 
            isTfReady={tfStatus === 'ready'} 
            activeModelType={activeModelType}
            onEmotionPredicted={handlePredictionIntercept}
            onFaceBoxDetected={handleFaceBoxDetected}
            webcamRef={webcamRef}
            currentEmotion={currentEmotion}
          />
          
          {featureExtractor && (
            <TrainingLab 
              featureExtractor={featureExtractor}
              active={activeModelType === 'custom'}
              onToggleActive={handleToggleModelType}
              onCustomModelTrained={handleCustomModelTrained}
              webcamRef={webcamRef}
              faceBox={faceBox}
            />
          )}
        </div>
        
        {/* Right Column: Telemetry & Emojis */}
        <div style={{ display: 'flex', flexDirection: 'column' }}>
          <Telemetry 
            primaryEmotion={currentEmotion} 
            probabilities={probabilities} 
            inferenceTime={inferenceTime}
            fps={fps}
            activeModelType={activeModelType}
            customClasses={customClasses}
          />
        </div>
      </main>
    </div>
  );
}
