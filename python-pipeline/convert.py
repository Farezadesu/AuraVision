import os
import subprocess
import sys

def convert_model(model_path="emotion_model.h5", output_dir="../web-app/public/models/custom_emotion"):
    """
    Converts a Keras .h5 model to TensorFlow.js layers format.
    Saves the output to the specified React public directory.
    """
    if not os.path.exists(model_path):
        print(f"Error: Keras model file '{model_path}' not found. Please run train.py first.")
        sys.exit(1)
        
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Converting '{model_path}' to TensorFlow.js format...")
    print(f"Output directory: '{output_dir}'")
    
    # Run the tensorflowjs_converter command line utility
    command = [
        "tensorflowjs_converter",
        "--input_format", "keras",
        model_path,
        output_dir
    ]
    
    try:
        result = subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        print("Conversion output:")
        print(result.stdout)
        print(f"Success! Converted model files saved in '{output_dir}'")
        print("Files created:")
        for f in os.listdir(output_dir):
            print(f"  - {f}")
    except subprocess.CalledProcessError as e:
        print("Error: Conversion failed!")
        print("Error details:")
        print(e.stderr)
        print("\nMake sure you have 'tensorflowjs' installed in your Python environment:")
        print("  pip install tensorflowjs")
        sys.exit(1)
    except FileNotFoundError:
        print("\nError: 'tensorflowjs_converter' executable not found.")
        print("Please ensure you have installed the package and that your Python scripts folder is in your PATH.")
        print("To install: pip install tensorflowjs")
        sys.exit(1)

if __name__ == "__main__":
    convert_model()
