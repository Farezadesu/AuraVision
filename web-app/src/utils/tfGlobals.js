/**
 * TensorFlow.js wrapper — re-exports the CDN-loaded globals.
 * TF.js is loaded via <script> tags in index.html to avoid
 * Vite/Rolldown bundler compatibility issues.
 */

// @ts-ignore — loaded globally from CDN
const tf = window.tf;
// @ts-ignore — loaded globally from CDN
const blazeface = window.blazeface;

export { tf, blazeface };
