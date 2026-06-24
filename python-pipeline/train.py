import os
import glob
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
import cv2

def load_dataset(dataset_dir="dataset"):
    """
    Loads facial images from the subdirectories of dataset_dir.
    Resizes images to 128x128 and normalizes pixels.
    """
    # Check if dataset exists, if not generate it
    if not os.path.exists(dataset_dir) or len(os.listdir(dataset_dir)) == 0:
        print("Dataset directory not found or empty. Generating synthetic faces first...")
        from generate_synthetic import create_synthetic_dataset
        create_synthetic_dataset(output_dir=dataset_dir, num_images_per_class=120)
        
    classes = sorted([d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))])
    class_to_idx = {class_name: idx for idx, class_name in enumerate(classes)}
    
    print(f"Detected classes: {class_to_idx}")
    
    images = []
    labels = []
    
    for class_name in classes:
        class_path = os.path.join(dataset_dir, class_name)
        file_paths = glob.glob(os.path.join(class_path, "*.png")) + glob.glob(os.path.join(class_path, "*.jpg"))
        
        print(f"Loading {len(file_paths)} images for class '{class_name}'...")
        for img_path in file_paths:
            # Read in grayscale
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            # Resize to 128x128
            img = cv2.resize(img, (128, 128))
            images.append(img)
            labels.append(class_to_idx[class_name])
            
    images = np.array(images, dtype=np.float32) / 255.0
    images = np.expand_dims(images, axis=-1) # Add channel dimension (128, 128, 1)
    labels = np.array(labels, dtype=np.int32)
    
    return images, labels, classes, class_to_idx

def build_model(input_shape=(128, 128, 1), num_classes=5):
    """
    Builds a lightweight 2D CNN optimized for real-time inference.
    """
    model = models.Sequential([
        layers.Input(shape=input_shape),
        
        # Conv Block 1
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.Activation('relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.2),
        
        # Conv Block 2
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.Activation('relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Conv Block 3
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.Activation('relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.3),
        
        # Flatten & Dense
        layers.Flatten(),
        layers.Dense(128),
        layers.Activation('relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        
        # Output layer (softmax probabilities)
        layers.Dense(num_classes, activation='softmax')
    ])
    
    return model

def main():
    # Load dataset
    images, labels, classes, class_to_idx = load_dataset()
    
    if len(images) == 0:
        print("Error: No images loaded. Please check your dataset folder.")
        return
        
    num_classes = len(classes)
    
    # Split into train and validation sets (80% train, 20% test)
    X_train, X_val, y_train, y_val = train_test_split(images, labels, test_size=0.2, random_state=42, stratify=labels)
    
    print(f"Train set size: {X_train.shape[0]} images")
    print(f"Validation set size: {X_val.shape[0]} images")
    
    # Build CNN
    model = build_model(input_shape=(128, 128, 1), num_classes=num_classes)
    model.summary()
    
    # Compile
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Train
    epochs = 15
    batch_size = 32
    print(f"Starting training for {epochs} epochs...")
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=1
    )
    
    # Evaluate
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    print(f"Validation Accuracy: {val_acc:.4f}")
    
    # Save model
    model_filename = "emotion_model.h5"
    model.save(model_filename)
    print(f"Successfully saved Keras model to '{model_filename}'")
    
    # Save class indices metadata for reference
    import json
    metadata = {
        "classes": classes,
        "class_to_idx": class_to_idx,
        "input_shape": [128, 128, 1]
    }
    with open("model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=4)
    print("Saved 'model_metadata.json'")
    
    print("\nTo convert this model to TensorFlow.js format, run: python convert.py")

if __name__ == "__main__":
    main()
