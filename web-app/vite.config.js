import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  optimizeDeps: {
    // TF.js is loaded from CDN — exclude npm packages from optimizer
    exclude: ['@tensorflow/tfjs', '@tensorflow-models/blazeface']
  },
  build: {
    // Suppress chunk size warning for the TF.js CDN bundle
    chunkSizeWarningLimit: 1500
  }
})
