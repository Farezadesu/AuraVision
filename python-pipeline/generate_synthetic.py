import os
import cv2
import numpy as np
import random

def create_synthetic_dataset(output_dir="dataset", num_images_per_class=100):
    """
    Generates a synthetic dataset of facial emotions using OpenCV shapes.
    Creates 128x128 grayscale images of faces with happy, sad, angry, surprised, and fearful expressions.
    """
    classes = ["angry", "fear", "happy", "sad", "surprise"]
    img_size = 128
    
    print(f"Generating synthetic dataset in '{output_dir}'...")
    
    for label in classes:
        class_dir = os.path.join(output_dir, label)
        os.makedirs(class_dir, exist_ok=True)
        
        for i in range(num_images_per_class):
            # Create black canvas
            img = np.zeros((img_size, img_size), dtype=np.uint8)
            
            # Randomize center slightly for translation invariance
            cx = img_size // 2 + random.randint(-4, 4)
            cy = img_size // 2 + random.randint(-4, 4)
            radius = 45 + random.randint(-3, 3)
            
            # Draw face outline (cozy round head)
            cv2.circle(img, (cx, cy), radius, 255, 2)
            
            # Eye positions relative to center
            eye_y = cy - 16 + random.randint(-2, 2)
            left_eye_x = cx - 18 + random.randint(-2, 2)
            right_eye_x = cx + 18 + random.randint(-2, 2)
            
            # Draw eyes and eyebrows based on emotion
            if label == "happy":
                # Happy eyes: arcs or simple circles
                cv2.circle(img, (left_eye_x, eye_y), 4, 255, -1)
                cv2.circle(img, (right_eye_x, eye_y), 4, 255, -1)
                # Smiley mouth
                cv2.ellipse(img, (cx, cy + 10), (18, 12), 0, 0, 180, 255, 2)
                
            elif label == "sad":
                # Sad eyes
                cv2.circle(img, (left_eye_x, eye_y), 4, 255, -1)
                cv2.circle(img, (right_eye_x, eye_y), 4, 255, -1)
                # Sad eyebrows (slanted up in the middle)
                cv2.line(img, (left_eye_x - 6, eye_y - 6), (left_eye_x + 6, eye_y - 10), 255, 2)
                cv2.line(img, (right_eye_x + 6, eye_y - 6), (right_eye_x - 6, eye_y - 10), 255, 2)
                # Frowny mouth
                cv2.ellipse(img, (cx, cy + 22), (18, 12), 0, 180, 360, 255, 2)
                
            elif label == "angry":
                # Angry eyes
                cv2.circle(img, (left_eye_x, eye_y), 4, 255, -1)
                cv2.circle(img, (right_eye_x, eye_y), 4, 255, -1)
                # Angry eyebrows (slanted down in the middle)
                cv2.line(img, (left_eye_x - 6, eye_y - 10), (left_eye_x + 6, eye_y - 6), 255, 2)
                cv2.line(img, (right_eye_x + 6, eye_y - 10), (right_eye_x - 6, eye_y - 6), 255, 2)
                # Angry mouth (straight line or slight frown)
                cv2.line(img, (cx - 15, cy + 15), (cx + 15, cy + 15), 255, 2)
                
            elif label == "surprise":
                # Surprised eyes: large open circles
                cv2.circle(img, (left_eye_x, eye_y), 7, 255, 2)
                cv2.circle(img, (right_eye_x, eye_y), 7, 255, 2)
                # Surprised mouth: big O
                cv2.circle(img, (cx, cy + 15), 10, 255, 2)
                
            elif label == "fear":
                # Fear eyes: small wide eyes
                cv2.circle(img, (left_eye_x, eye_y), 5, 255, 2)
                cv2.circle(img, (right_eye_x, eye_y), 5, 255, 2)
                # Shivering eyebrows (wavy or highly slanted)
                cv2.line(img, (left_eye_x - 6, eye_y - 8), (left_eye_x + 6, eye_y - 12), 255, 2)
                cv2.line(img, (right_eye_x + 6, eye_y - 8), (right_eye_x - 6, eye_y - 12), 255, 2)
                # Small trembling mouth
                cv2.ellipse(img, (cx, cy + 15), (10, 5), 0, 0, 360, 255, 2)

            # Apply a random rotation to simulate head tilt
            angle = random.uniform(-10, 10)
            M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
            img = cv2.warpAffine(img, M, (img_size, img_size))
            
            # Add subtle random Gaussian noise to help generalization
            noise = np.random.normal(0, 5, img.shape).astype(np.float32)
            img_noisy = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            
            # Save image
            img_path = os.path.join(class_dir, f"face_{i:04d}.png")
            cv2.imwrite(img_path, img_noisy)
            
    print(f"Successfully generated {len(classes) * num_images_per_class} synthetic images.")

if __name__ == "__main__":
    create_synthetic_dataset()
