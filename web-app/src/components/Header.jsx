import React from 'react';
import { Sparkles, Heart } from 'lucide-react';

export default function Header({ status }) {
  let statusText = 'Warming up...';
  let isActive = false;

  if (status === 'initializing') {
    statusText = 'Lighting the hearth... (Loading TF.js)';
  } else if (status === 'loading_models') {
    statusText = 'Dusting off the models... (Loading AI)';
  } else if (status === 'ready') {
    statusText = 'Cozy and active (WebGL GPU)';
    isActive = true;
  } else if (status === 'no_camera') {
    statusText = 'Waiting for camera access...';
  } else if (status === 'error') {
    statusText = 'Oops! Something went wrong.';
  }

  return (
    <header className="cozy-header">
      <div className="logo-section">
        <div className="logo-icon">
          <Sparkles size={20} fill="currentColor" />
        </div>
        <div>
          <h1>AuraVision</h1>
          <span>Your cozy emotion-reactive companion</span>
        </div>
      </div>
      
      <div className="status-badge">
        <span className={`status-dot ${isActive ? 'active' : ''}`}></span>
        <span>{statusText}</span>
        <Heart size={14} className="cozy-heart" style={{ color: '#E88274', marginLeft: '4px' }} fill="#E88274" />
      </div>
    </header>
  );
}
