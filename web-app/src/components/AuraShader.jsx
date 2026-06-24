import React, { useEffect, useRef } from 'react';
import { EMOTIONS_CONFIG } from '../utils/emotionClassifier';

// Vertex Shader: Passes position through
const VERTEX_SHADER_SOURCE = `
  attribute vec2 position;
  varying vec2 v_texCoord;
  void main() {
    v_texCoord = position * 0.5 + 0.5;
    gl_Position = vec4(position, 0.0, 1.0);
  }
`;

// Fragment Shader: Renders organic, flowing noise-based cozy aura around the face
const FRAGMENT_SHADER_SOURCE = `
  precision mediump float;
  varying vec2 v_texCoord;
  
  uniform vec2 u_resolution;
  uniform float u_time;
  uniform vec2 u_faceCenter;
  uniform vec2 u_faceSize;
  uniform vec3 u_auraColor;
  uniform float u_motionSpeed;
  uniform float u_turbulence;

  // Pseudo-random noise helper
  float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
  }

  // 2D Noise function
  float noise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash(i + vec2(0.0, 0.0)), hash(i + vec2(1.0, 0.0)), u.x),
               mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), u.x), u.y);
  }

  // Fractal Brownian Motion (FBM) for rich, organic liquid-like texture
  float fbm(vec2 p) {
    float v = 0.0;
    float a = 0.5;
    vec2 shift = vec2(100.0);
    // Rotate to reduce axial bias
    mat2 rot = mat2(cos(0.5), sin(0.5), -sin(0.5), cos(0.5));
    for (int i = 0; i < 4; ++i) {
      v += a * noise(p);
      p = rot * p * 2.0 + shift;
      a *= 0.5;
    }
    return v;
  }

  void main() {
    // Correct aspect ratio
    vec2 st = gl_FragCoord.xy / u_resolution.xy;
    float aspect = u_resolution.x / u_resolution.y;
    
    // Calculate normalized distance from current pixel to face center
    vec2 diff = (st - u_faceCenter);
    diff.x *= aspect; // Adjust for width aspect ratio
    
    // Scale distance based on face size to make aura fit the face
    float faceRadius = max(u_faceSize.x * aspect, u_faceSize.y) * 0.7;
    // Prevent division by zero
    faceRadius = max(faceRadius, 0.05);
    
    // Angle of current pixel relative to face center
    float angle = atan(diff.y, diff.x);
    float dist = length(diff);

    // Create moving organic coordinates for the noise
    vec2 noiseCoords = vec2(cos(angle), sin(angle)) * 2.0;
    noiseCoords.x += u_time * u_motionSpeed * 0.5;
    noiseCoords.y += u_time * u_motionSpeed;
    
    // Generate organic wavy boundary using FBM noise
    float wave = fbm(noiseCoords * u_turbulence) * 0.45;
    
    // Soft glowing edge boundary around the face
    float targetDist = faceRadius + wave * faceRadius * 0.8;
    
    // Calculate glow gradient
    // Near face: transparent. As we go outward: glow peak, then fade to black.
    float glowWidth = faceRadius * 1.5;
    float distToBoundary = dist - targetDist;
    
    float auraGlow = 0.0;
    if (distToBoundary > 0.0) {
      // Glow fades out as we move away from the face boundary
      auraGlow = exp(-distToBoundary * (3.5 / glowWidth));
    } else {
      // Gentle soft fade on the inside of the face boundary so it's not a harsh cutoff
      auraGlow = exp(distToBoundary * (5.0 / faceRadius));
    }
    
    // Add subtle ambient breathing pulse
    float pulse = 0.85 + 0.15 * sin(u_time * 2.0);
    auraGlow *= pulse;
    
    // Apply warm vignette at the very outer edges of the canvas for cozy atmosphere
    vec2 uv = st * (1.0 - st.yx);
    float vignette = uv.x * uv.y * 15.0;
    vignette = clamp(pow(vignette, 0.25), 0.0, 1.0);
    
    // Combine colors
    vec3 finalColor = u_auraColor * auraGlow;
    
    // Add a second inner bright rim for high-quality glow appearance
    float innerRim = exp(-abs(dist - targetDist) * (15.0 / faceRadius));
    finalColor += u_auraColor * innerRim * 0.4;
    
    // Soft opacity factor: transparent in center, glowing around, fades at borders
    float alpha = clamp(auraGlow * 0.8 + innerRim * 0.3, 0.0, 1.0) * vignette;
    
    // Output transparent glow
    gl_FragColor = vec4(finalColor, alpha);
  }
`;

export default function AuraShader({ faceBox, primaryEmotion }) {
  const canvasRef = useRef(null);
  const animationRef = useRef(null);
  const stateRef = useRef({
    time: 0,
    activeColor: [0.61, 0.77, 0.67], // Starts at neutral sage green
    motionSpeed: 1.0,
    turbulence: 1.0
  });

  // Keep track of primary emotion and target values
  const emotionConfig = EMOTIONS_CONFIG[primaryEmotion] || EMOTIONS_CONFIG.neutral;
  const targetColor = emotionConfig.color;

  // Set motion physics depending on cozy emotion state
  let targetSpeed = 1.0;
  let targetTurbulence = 1.2;

  switch (primaryEmotion) {
    case 'happy':
      targetSpeed = 1.8; // Happy: lively rising warmth
      targetTurbulence = 1.5;
      break;
    case 'sad':
      targetSpeed = 0.4; // Sad: slow, heavy, calm
      targetTurbulence = 0.8;
      break;
    case 'angry':
      targetSpeed = 2.5; // Angry: rapid, crackling heat
      targetTurbulence = 2.2;
      break;
    case 'surprise':
      targetSpeed = 1.6; // Surprise: pulsing, floating energy
      targetTurbulence = 1.8;
      break;
    case 'fear':
      targetSpeed = 2.0; // Fear: shivering, rapid waves
      targetTurbulence = 2.5;
      break;
    case 'neutral':
    default:
      targetSpeed = 0.8; // Neutral: peaceful breathing
      targetTurbulence = 1.0;
      break;
  }

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    // Use WebGL context
    const gl = canvas.getContext('webgl', { alpha: true, premultipliedAlpha: false });
    if (!gl) {
      console.warn('WebGL not supported in this browser.');
      return;
    }

    // Compile Shader Helper
    const compileShader = (source, type) => {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
        console.error('Shader compilation error:', gl.getShaderInfoLog(shader));
        gl.deleteShader(shader);
        return null;
      }
      return shader;
    };

    const vertexShader = compileShader(VERTEX_SHADER_SOURCE, gl.VERTEX_SHADER);
    const fragmentShader = compileShader(FRAGMENT_SHADER_SOURCE, gl.FRAGMENT_SHADER);
    if (!vertexShader || !fragmentShader) return;

    // Link Program
    const program = gl.createProgram();
    gl.attachShader(program, vertexShader);
    gl.attachShader(program, fragmentShader);
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      console.error('Shader program linking error:', gl.getProgramInfoLog(program));
      return;
    }

    // Set up vertex buffer (full screen quad)
    const vertices = new Float32Array([
      -1.0, -1.0,
       1.0, -1.0,
      -1.0,  1.0,
      -1.0,  1.0,
       1.0, -1.0,
       1.0,  1.0,
    ]);

    const buffer = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);

    // Get Attribute and Uniform locations
    const positionLocation = gl.getAttribLocation(program, 'position');
    const resolutionLocation = gl.getUniformLocation(program, 'u_resolution');
    const timeLocation = gl.getUniformLocation(program, 'u_time');
    const faceCenterLocation = gl.getUniformLocation(program, 'u_faceCenter');
    const faceSizeLocation = gl.getUniformLocation(program, 'u_faceSize');
    const auraColorLocation = gl.getUniformLocation(program, 'u_auraColor');
    const motionSpeedLocation = gl.getUniformLocation(program, 'u_motionSpeed');
    const turbulenceLocation = gl.getUniformLocation(program, 'u_turbulence');

    // Handle canvas resizing
    const resizeCanvas = () => {
      const displayWidth = canvas.clientWidth;
      const displayHeight = canvas.clientHeight;
      if (canvas.width !== displayWidth || canvas.height !== displayHeight) {
        canvas.width = displayWidth;
        canvas.height = displayHeight;
        gl.viewport(0, 0, canvas.width, canvas.height);
      }
    };

    // Animation Loop
    let lastTime = 0;
    const render = (now) => {
      now *= 0.001; // Convert to seconds
      const deltaTime = now - lastTime;
      lastTime = now;
      
      resizeCanvas();
      
      // Clear canvas
      gl.clearColor(0.0, 0.0, 0.0, 0.0);
      gl.clear(gl.COLOR_BUFFER_BIT);

      gl.useProgram(program);

      // Bind positions
      gl.enableVertexAttribArray(positionLocation);
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
      gl.vertexAttribPointer(positionLocation, 2, gl.FLOAT, false, 0, 0);

      // Smoothly interpolate (lerp) color, speed, and turbulence in the state
      const state = stateRef.current;
      state.time += deltaTime;

      // Color Lerp: smooth transitions
      const lerpFactor = 0.08; // Cozy slow blending
      state.activeColor[0] += (targetColor[0] - state.activeColor[0]) * lerpFactor;
      state.activeColor[1] += (targetColor[1] - state.activeColor[1]) * lerpFactor;
      state.activeColor[2] += (targetColor[2] - state.activeColor[2]) * lerpFactor;

      // Physics Lerp
      state.motionSpeed += (targetSpeed - state.motionSpeed) * lerpFactor;
      state.turbulence += (targetTurbulence - state.turbulence) * lerpFactor;

      // Set Uniforms
      gl.uniform2f(resolutionLocation, canvas.width, canvas.height);
      gl.uniform1f(timeLocation, state.time);
      
      // Calculate face uniforms
      if (faceBox) {
        // BlazeFace boxes are relative to video dimensions. Let's compute normalized center.
        // Note: faceBox coordinates are already mapped to 0-1 relative to the video feed.
        gl.uniform2f(faceCenterLocation, faceBox.x + faceBox.width / 2, faceBox.y + faceBox.height / 2);
        gl.uniform2f(faceSizeLocation, faceBox.width, faceBox.height);
      } else {
        // Default: slow breathing aura centered in screen if no face detected
        gl.uniform2f(faceCenterLocation, 0.5, 0.5);
        gl.uniform2f(faceSizeLocation, 0.25, 0.33);
      }

      gl.uniform3fv(auraColorLocation, state.activeColor);
      gl.uniform1f(motionSpeedLocation, state.motionSpeed);
      gl.uniform1f(turbulenceLocation, state.turbulence);

      // Draw
      gl.drawArrays(gl.TRIANGLES, 0, 6);

      animationRef.current = requestAnimationFrame(render);
    };

    animationRef.current = requestAnimationFrame(render);

    // Cleanup
    return () => {
      cancelAnimationFrame(animationRef.current);
      gl.deleteBuffer(buffer);
      gl.deleteProgram(program);
      gl.deleteShader(vertexShader);
      gl.deleteShader(fragmentShader);
    };
  }, [targetColor, targetSpeed, targetTurbulence, faceBox]);

  return (
    <canvas 
      ref={canvasRef} 
      className="overlay-canvas" 
      style={{ zIndex: 2 }}
    />
  );
}
