import React, { useState, useEffect } from 'react';
import { ChefHat, Flame, RefreshCw, Sparkles } from 'lucide-react';
import { tf } from '../utils/tfGlobals';

export default function TrainingLab({ 
  featureExtractor, 
  active, 
  onToggleActive, 
  onCustomModelTrained,
  webcamRef,
  faceBox
}) {
  const [samples, setSamples] = useState({
    poseA: [], // Sunny Smile
    poseB: [], // Cozy Pondering
    poseC: []  // Warm Relaxed
  });
  
  const [isCapturing, setIsCapturing] = useState(null); // 'poseA', 'poseB', 'poseC' or null
  const [isTraining, setIsTraining] = useState(false);
  const [trainingProgress, setTrainingProgress] = useState(0);
  const [loss, setLoss] = useState(null);
  const [hasTrainedModel, setHasTrainedModel] = useState(false);

  // Class names for custom training
  const classes = ['Sunny Smile', 'Cozy Pondering', 'Warm Relaxed'];

  // Handle capturing embeddings from webcam in real-time
  useEffect(() => {
    if (!isCapturing || !featureExtractor || !webcamRef.current) return;

    let active = true;
    
    const captureFrame = async () => {
      if (!active || !isCapturing) return;
      
      const video = webcamRef.current;
      if (video.readyState === 4) {
        try {
          // Extract face embedding using TF.js
          const embedding = tf.tidy(() => {
            // Convert video frame to tensor
            const tensor = tf.browser.fromPixels(video);
            
            // Crop face if faceBox is available, otherwise resize whole image
            let cropped;
            if (faceBox) {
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
              cropped = tf.image.resizeBilinear(tensor, [128, 128]);
            }

            // Grayscale, normalize, and get 128D embedding
            const gray = cropped.mean(2).expandDims(-1);
            const normalized = gray.toFloat().div(255.0).expandDims(0);
            return featureExtractor.predict(normalized);
          });

          // Convert tensor to array and save
          const embArray = await embedding.array();
          embedding.dispose();

          setSamples(prev => ({
            ...prev,
            [isCapturing]: [...prev[isCapturing], embArray[0]]
          }));
        } catch (err) {
          console.error('Error capturing embedding:', err);
        }
      }

      // Schedule next frame capture quickly
      if (active) {
        setTimeout(captureFrame, 100);
      }
    };

    captureFrame();

    return () => {
      active = false;
    };
  }, [isCapturing, featureExtractor, webcamRef, faceBox]);

  // Start/Stop capturing samples
  const handleCapturePress = (poseKey) => {
    if (isCapturing === poseKey) {
      setIsCapturing(null);
    } else {
      setIsCapturing(poseKey);
    }
  };

  // Clear samples
  const handleReset = () => {
    setSamples({ poseA: [], poseB: [], poseC: [] });
    setLoss(null);
    setHasTrainedModel(false);
    if (active) onToggleActive(false);
  };

  // Train the custom neural network
  const handleTrain = async () => {
    const allSamples = [...samples.poseA, ...samples.poseB, ...samples.poseC];
    if (allSamples.length < 15) {
      alert('Please capture at least 5 samples for each pose first.');
      return;
    }

    setIsTraining(true);
    setTrainingProgress(0);

    // Prepare training data tensors
    const { xs, ys } = tf.tidy(() => {
      const inputs = [];
      const targets = [];

      samples.poseA.forEach(emb => {
        inputs.push(emb);
        targets.push([1, 0, 0]); // One-hot Pose A
      });
      samples.poseB.forEach(emb => {
        inputs.push(emb);
        targets.push([0, 1, 0]); // One-hot Pose B
      });
      samples.poseC.forEach(emb => {
        inputs.push(emb);
        targets.push([0, 0, 1]); // One-hot Pose C
      });

      return {
        xs: tf.tensor2d(inputs, [inputs.length, 128]),
        ys: tf.tensor2d(targets, [targets.length, 3])
      };
    });

    // Define a lightweight cozy classifier model
    const model = tf.sequential({
      layers: [
        tf.layers.dense({ inputShape: [128], units: 16, activation: 'relu' }),
        tf.layers.dense({ units: 3, activation: 'softmax' })
      ]
    });

    model.compile({
      optimizer: tf.train.adam(0.01),
      loss: 'categoricalCrossentropy',
      metrics: ['accuracy']
    });

    const epochs = 40;

    try {
      await model.fit(xs, ys, {
        epochs: epochs,
        batchSize: 8,
        callbacks: {
          onEpochEnd: (epoch, logs) => {
            setTrainingProgress(Math.round(((epoch + 1) / epochs) * 100));
            setLoss(logs.loss.toFixed(4));
          }
        }
      });

      // Cleanup training data tensors
      xs.dispose();
      ys.dispose();

      setHasTrainedModel(true);
      setIsTraining(false);
      
      // Pass the trained custom brain up to App.jsx
      onCustomModelTrained(model, classes);
      
      // Auto-activate the custom brain
      onToggleActive(true);
    } catch (err) {
      console.error('Training failed:', err);
      setIsTraining(false);
    }
  };

  const totalSamples = samples.poseA.length + samples.poseB.length + samples.poseC.length;

  return (
    <div className="cozy-card" style={{ marginTop: '24px' }}>
      <div className="card-title">
        <ChefHat size={22} />
        <h2>The Cozy Workshop</h2>
      </div>
      
      <p style={{ fontSize: '0.95rem', color: 'var(--text-muted)', marginBottom: '16px' }}>
        Teach AuraVision your own custom poses! Hold down or click the buttons below to record your face, then bake a custom brain in real-time.
      </p>

      <div className="workshop-grid">
        {/* Toggle Custom Model */}
        {hasTrainedModel && (
          <div className="toggle-container">
            <span className="toggle-label" style={{ color: 'var(--text-main)' }}>
              {active ? '🌸 Custom Brain Active' : '💤 Custom Brain Dormant'}
            </span>
            <label className="switch">
              <input 
                type="checkbox" 
                checked={active} 
                onChange={(e) => onToggleActive(e.target.checked)} 
              />
              <span className="slider"></span>
            </label>
          </div>
        )}

        {/* Capture Buttons */}
        <div className="capture-controls">
          <button 
            type="button"
            className={`capture-btn ${samples.poseA.length > 0 ? 'has-samples' : ''}`}
            onClick={() => handleCapturePress('poseA')}
            style={isCapturing === 'poseA' ? { borderColor: 'var(--accent-honey)', background: '#FEF3C7' } : {}}
            disabled={isTraining}
          >
            <span>☀️ Sunny Smile</span>
            <span className="sample-count">{samples.poseA.length} frames</span>
            <span style={{ fontSize: '0.8rem', fontWeight: 500, color: 'var(--text-muted)' }}>
              {isCapturing === 'poseA' ? '🔴 Recording...' : 'Click to Record'}
            </span>
          </button>

          <button 
            type="button"
            className={`capture-btn ${samples.poseB.length > 0 ? 'has-samples' : ''}`}
            onClick={() => handleCapturePress('poseB')}
            style={isCapturing === 'poseB' ? { borderColor: 'var(--accent-honey)', background: '#FEF3C7' } : {}}
            disabled={isTraining}
          >
            <span>💭 Cozy Pondering</span>
            <span className="sample-count">{samples.poseB.length} frames</span>
            <span style={{ fontSize: '0.8rem', fontWeight: 500, color: 'var(--text-muted)' }}>
              {isCapturing === 'poseB' ? '🔴 Recording...' : 'Click to Record'}
            </span>
          </button>

          <button 
            type="button"
            className={`capture-btn ${samples.poseC.length > 0 ? 'has-samples' : ''}`}
            onClick={() => handleCapturePress('poseC')}
            style={isCapturing === 'poseC' ? { borderColor: 'var(--accent-honey)', background: '#FEF3C7' } : {}}
            disabled={isTraining}
          >
            <span>🤗 Warm Relaxed</span>
            <span className="sample-count">{samples.poseC.length} frames</span>
            <span style={{ fontSize: '0.8rem', fontWeight: 500, color: 'var(--text-muted)' }}>
              {isCapturing === 'poseC' ? '🔴 Recording...' : 'Click to Record'}
            </span>
          </button>
        </div>

        {/* Training Action */}
        <div style={{ display: 'flex', gap: '12px', marginTop: '8px' }}>
          <button
            type="button"
            className="cozy-btn"
            style={{ flex: 1, background: 'var(--accent-sage)', boxShadow: '0 4px 12px rgba(139, 177, 154, 0.25)' }}
            disabled={totalSamples < 15 || isTraining}
            onClick={handleTrain}
          >
            {isTraining ? <RefreshCw className="animate-spin" size={18} /> : <Sparkles size={18} />}
            {isTraining ? 'Baking Brain...' : 'Bake Custom Brain'}
          </button>
          
          <button
            type="button"
            className="cozy-btn secondary"
            onClick={handleReset}
            disabled={isTraining || totalSamples === 0}
          >
            Reset
          </button>
        </div>

        {/* Progress Bar & Training Telemetry */}
        {(isTraining || loss !== null) && (
          <div className="training-progress-container">
            <div className="training-stats">
              <span>{isTraining ? 'Baking progress:' : 'Brain baked!'}</span>
              <span>Loss: {loss || 'Calculating...'}</span>
            </div>
            <div className="training-progress-bar">
              <div 
                className="training-progress-fill" 
                style={{ width: `${trainingProgress}%` }}
              />
            </div>
            <span style={{ fontSize: '0.8rem', color: 'var(--text-muted)', textAlign: 'center', display: 'block' }}>
              {isTraining ? 'Gently adjusting synaptic nodes...' : 'Ready to use! Try toggling on your custom brain.'}
            </span>
          </div>
        )}
      </div>
    </div>
  );
}
