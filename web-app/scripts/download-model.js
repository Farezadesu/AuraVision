import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const MODEL_URL_BASE = 'https://huggingface.co/dafisnadhif/human-emotion-recognition/resolve/main/tfjs_model';
const FILES_TO_DOWNLOAD = ['model.json', 'group1-shard1of1.bin'];
const OUTPUT_DIR = path.join(__dirname, '..', 'public', 'models', 'pretrained_emotion');

async function downloadFile(url, destPath) {
  console.log(`Downloading ${url} -> ${destPath}...`);
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to download ${url}: ${response.status} ${response.statusText}`);
  }
  const arrayBuffer = await response.arrayBuffer();
  const buffer = Buffer.from(arrayBuffer);
  fs.writeFileSync(destPath, buffer);
}

async function main() {
  try {
    // Ensure output directory exists
    fs.mkdirSync(OUTPUT_DIR, { recursive: true });
    
    for (const fileName of FILES_TO_DOWNLOAD) {
      const fileUrl = `${MODEL_URL_BASE}/${fileName}`;
      const destPath = path.join(OUTPUT_DIR, fileName);
      await downloadFile(fileUrl, destPath);
    }
    
    console.log('\nSuccess! Pre-trained emotion model downloaded successfully.');
    console.log(`Saved in: ${OUTPUT_DIR}`);
  } catch (error) {
    console.error('\nError downloading model:', error);
    process.exit(1);
  }
}

main();
