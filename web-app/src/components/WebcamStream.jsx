import React, { useEffect, useRef, useState, useCallback } from 'react';
import { Camera, CameraOff } from 'lucide-react';
import { loadFaceDetector, predictEmotion, EMOTIONS_CONFIG } from '../utils/emotionClassifier';
import AuraShader from './AuraShader';

export default function WebcamStream({ 
  isTfReady, 
  activeModelType,
  onEmotionPredicted, 
  onFaceBoxDetected,
  webcamRef,
  currentEmotion
}) {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const hiddenCanvasRef = useRef(null);
  
  const [hasCamera, setHasCamera] = useState(null); // null, true, false
  const [detector, setDetector] = useState(null);
  const [faceBox, setFaceBox] = useState(null);

  // Keep mutable refs for values used inside the animation loop
  // so the loop doesn't need to restart when they change
  const faceBoxRef = useRef(null);
  const emotionRef = useRef(currentEmotion);
  const onEmotionRef = useRef(onEmotionPredicted);
  const onFaceBoxRef = useRef(onFaceBoxDetected);

  useEffect(() => { faceBoxRef.current = faceBox; }, [faceBox]);
  useEffect(() => { emotionRef.current = currentEmotion; }, [currentEmotion]);
  useEffect(() => { onEmotionRef.current = onEmotionPredicted; }, [onEmotionPredicted]);
  useEffect(() => { onFaceBoxRef.current = onFaceBoxDetected; }, [onFaceBoxDetected]);

  // Sync external webcamRef for custom training lab
  useEffect(() => {
    if (videoRef.current) {
      webcamRef.current = videoRef.current;
    }
  });

  // Load BlazeFace detector once TF is ready
  useEffect(() => {
    if (!isTfReady) return;
    
    let active = true;
    async function initDetector() {
      try {
        const faceModel = await loadFaceDetector();
        if (active) {
          setDetector(faceModel);
        }
      } catch (err) {
        console.error('Failed to load face detector:', err);
      }
    }
    initDetector();
    
    return () => {
      active = false;
    };
  }, [isTfReady]);

  // Request webcam access
  const startCamera = useCallback(async () => {
    try {
      setHasCamera(null);
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: 'user' },
        audio: false
      });
      
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.play().catch(e => console.error("Error playing video:", e));
        setHasCamera(true);
      }
    } catch (err) {
      console.error('Webcam access error:', err);
      setHasCamera(false);
    }
  }, []);

  useEffect(() => {
    startCamera();
    
    return () => {
      if (videoRef.current && videoRef.current.srcObject) {
        const tracks = videoRef.current.srcObject.getTracks();
        tracks.forEach(track => track.stop());
      }
    };
  }, [startCamera]);

  // Main Detection Loop — only restarts when detector or camera change
  useEffect(() => {
    if (!detector || !hasCamera || !videoRef.current) return;

    let active = true;
    let lastInferenceTime = 0;

    const hiddenCanvas = hiddenCanvasRef.current || document.createElement('canvas');
    hiddenCanvas.width = 128;
    hiddenCanvas.height = 128;
    const hiddenCtx = hiddenCanvas.getContext('2d');

    const detectionLoop = async () => {
      if (!active || !videoRef.current) return;

      const video = videoRef.current;
      const canvas = canvasRef.current;

      if (video.readyState === 4 && canvas) {
        const ctx = canvas.getContext('2d');
        
        // Match canvas dimensions to video
        if (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight) {
          canvas.width = video.videoWidth;
          canvas.height = video.videoHeight;
        }

        // Clear canvas
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        try {
          // Throttle: run face detection + emotion prediction every ~100ms (10 FPS)
          const now = performance.now();
          if (now - lastInferenceTime >= 100) {
            const faces = await detector.estimateFaces(video, false);
            
            if (faces.length > 0) {
              const face = faces[0];
              const start = face.topLeft;
              const end = face.bottomRight;
              const size = [end[0] - start[0], end[1] - start[1]];

              const currentFaceBox = {
                x: start[0] / video.videoWidth,
                y: start[1] / video.videoHeight,
                width: size[0] / video.videoWidth,
                height: size[1] / video.videoHeight,
                pixelX: start[0],
                pixelY: start[1],
                pixelW: size[0],
                pixelH: size[1]
              };
              
              setFaceBox(currentFaceBox);
              onFaceBoxRef.current(currentFaceBox);

              // Crop face with padding and draw to 128x128 hidden canvas
              const padX = size[0] * 0.1;
              const padY = size[1] * 0.15;
              const cropX = Math.max(0, start[0] - padX);
              const cropY = Math.max(0, start[1] - padY);
              const cropW = Math.min(video.videoWidth - cropX, size[0] + padX * 2);
              const cropH = Math.min(video.videoHeight - cropY, size[1] + padY * 2);

              hiddenCtx.drawImage(video, cropX, cropY, cropW, cropH, 0, 0, 128, 128);

              // Run emotion prediction
              const startTime = performance.now();
              const prediction = await predictEmotion(hiddenCanvas);
              const endTime = performance.now();

              if (prediction) {
                onEmotionRef.current(
                  prediction.primaryEmotion, 
                  prediction.probabilities, 
                  Math.round(endTime - startTime)
                );
              }
            } else {
              setFaceBox(null);
              onFaceBoxRef.current(null);
            }
            lastInferenceTime = now;
          }

          // Draw cozy dashed bounding box around detected face
          const currentBox = faceBoxRef.current;
          if (currentBox) {
            const config = EMOTIONS_CONFIG[emotionRef.current] || EMOTIONS_CONFIG.neutral;
            ctx.save();
            ctx.strokeStyle = config.hex;
            ctx.lineWidth = 3;
            ctx.setLineDash([6, 6]);
            ctx.lineJoin = 'round';
            
            const r = 16;
            const x = currentBox.pixelX;
            const y = currentBox.pixelY;
            const w = currentBox.pixelW;
            const h = currentBox.pixelH;
            
            ctx.beginPath();
            ctx.moveTo(x + r, y);
            ctx.lineTo(x + w - r, y);
            ctx.quadraticCurveTo(x + w, y, x + w, y + r);
            ctx.lineTo(x + w, y + h - r);
            ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
            ctx.lineTo(x + r, y + h);
            ctx.quadraticCurveTo(x, y + h, x, y + h - r);
            ctx.lineTo(x, y + r);
            ctx.quadraticCurveTo(x, y, x + r, y);
            ctx.closePath();
            ctx.stroke();
            ctx.restore();
          }

        } catch (err) {
          console.error('Error in detection loop:', err);
        }
      }

      if (active) {
        requestAnimationFrame(detectionLoop);
      }
    };

    requestAnimationFrame(detectionLoop);

    return () => {
      active = false;
    };
  }, [detector, hasCamera]);

  // Render camera states
  if (hasCamera === false) {
    return (
      <div className="cozy-card">
        <div className="camera-wrapper">
          <div className="camera-placeholder">
            <CameraOff style={{ color: 'var(--color-sad)' }} />
            <h3>Camera Connection Sleeping</h3>
            <p style={{ fontSize: '0.9rem' }}>
              We need webcam access to visualize your cozy aura. Please check your browser permissions.
            </p>
            <button type="button" className="cozy-btn" onClick={startCamera}>
              Try Again
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="cozy-card">
      <div className="card-title">
        <Camera size={20} />
        <h2>Aura Mirror</h2>
      </div>

      <div className="camera-wrapper">
        <video 
          ref={videoRef} 
          className="webcam-video" 
          playsInline 
          muted 
          style={{ display: hasCamera ? 'block' : 'none' }}
        />
        {hasCamera && (
          <>
            <canvas 
              ref={canvasRef} 
              className="overlay-canvas" 
              style={{ zIndex: 3 }}
            />
            {/* The WebGL Aura layer */}
            <AuraShader 
              faceBox={faceBox} 
              primaryEmotion={currentEmotion} 
            />
          </>
        )}
        {!hasCamera && (
          <div className="camera-placeholder">
            <Camera style={{ color: 'var(--accent-honey)' }} />
            <h3>Lighting the Lantern...</h3>
            <p style={{ fontSize: '0.9rem' }}>Preparing your camera feed</p>
          </div>
        )}
      </div>
      
      {/* Hidden canvas used for face cropping */}
      <canvas ref={hiddenCanvasRef} style={{ display: 'none' }} />
    </div>
  );
}
