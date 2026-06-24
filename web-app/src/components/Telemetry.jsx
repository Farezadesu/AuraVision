import React from 'react';
import { BarChart3, Activity } from 'lucide-react';
import { EMOTIONS_CONFIG } from '../utils/emotionClassifier';

export default function Telemetry({ 
  primaryEmotion, 
  probabilities, 
  inferenceTime, 
  fps, 
  activeModelType,
  customClasses
}) {
  const currentEmotion = EMOTIONS_CONFIG[primaryEmotion] || EMOTIONS_CONFIG.neutral;
  
  // Custom classes mapping if using custom model
  const renderBars = () => {
    if (!probabilities) {
      return (
        <div style={{ color: 'var(--text-muted)', textAlign: 'center', padding: '24px 0' }}>
          Smile at the camera to start analysis...
        </div>
      );
    }

    return (
      <div className="emotion-bars-container">
        {Object.entries(probabilities).map(([key, val]) => {
          // Find config or fallback
          const config = EMOTIONS_CONFIG[key.toLowerCase()] || {
            label: key.charAt(0).toUpperCase() + key.slice(1),
            hex: 'var(--accent-honey)'
          };
          const percentage = Math.round(val * 100);
          
          return (
            <div key={key} className="emotion-bar-item">
              <div className="emotion-bar-label">
                <span>{config.label}</span>
                <span style={{ color: 'var(--text-muted)', fontWeight: 600 }}>{percentage}%</span>
              </div>
              <div className="emotion-bar-track">
                <div 
                  className="emotion-bar-fill" 
                  style={{ 
                    width: `${percentage}%`, 
                    backgroundColor: config.hex 
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    );
  };

  return (
    <div>
      {/* Primary Emotion Showcase */}
      <div className="emotion-display-card">
        <div className="emotion-emoji">{currentEmotion.emoji}</div>
        <div className="emotion-text">
          <h3 style={{ color: currentEmotion.hex }}>
            {activeModelType === 'custom' ? `Custom: ${primaryEmotion}` : `Feeling ${currentEmotion.label}!`}
          </h3>
          <p>{activeModelType === 'custom' ? 'Your custom trained neural network is running.' : currentEmotion.desc}</p>
        </div>
      </div>

      {/* Telemetry Chart Card */}
      <div className="cozy-card">
        <div className="card-title">
          <BarChart3 size={20} />
          <h2>Aura Telemetry</h2>
        </div>
        
        {renderBars()}

        {/* Telemetry Stats */}
        <div className="cozy-stats-grid">
          <div className="cozy-stat-box">
            <span className="cozy-stat-val">
              {inferenceTime ? `${inferenceTime} ms` : '--'}
            </span>
            <span className="cozy-stat-label">Inference Lag</span>
          </div>
          <div className="cozy-stat-box">
            <span className="cozy-stat-val">
              {fps ? `${fps} fps` : '--'}
            </span>
            <span className="cozy-stat-label">Telemetry Rate</span>
          </div>
        </div>
      </div>
    </div>
  );
}
