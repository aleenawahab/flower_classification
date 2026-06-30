import tensorflow as tf
from tensorflow.keras import layers, models

def build_model():
    """
    Builds a Convolutional Neural Network (CNN) model for classifying flower images.
    
    Returns:
        tf.keras.Model: The constructed Keras Sequential model.
    """
    model = models.Sequential([
        # Input layer specifying the expected dimensions of input images: 180x180 pixels with 3 color channels (RGB)
        layers.Input(shape=(180, 180, 3)),
        
        # First Convolutional block:
        # Conv2D: Learns 32 spatial filters of size 3x3 to extract low-level features (edges, textures).
        # ReLU activation: Introduces non-linearity into the model.
        layers.Conv2D(32, (3, 3), activation='relu'),
        # MaxPooling2D: Downsamples spatial dimensions (height & width) by a factor of 2, 
        # reducing computation and giving translation invariance.
        layers.MaxPooling2D(),
        
        # Second Convolutional block:
        # Conv2D: Learns 64 filters of size 3x3 to extract mid-level features (shapes, patterns).
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D(),
        
        # Third Convolutional block:
        # Conv2D: Learns 128 filters of size 3x3 to extract high-level features (complex parts of flowers).
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D(),
        
        # Dropout: Randomly sets 20% of activation outputs to 0 during training to prevent overfitting.
        layers.Dropout(0.2),
        
        # Flatten: Reshapes the 3D feature maps into a 1D feature vector for input into the dense layers.
        layers.Flatten(),
        
        # Fully Connected (Dense) layer:
        # Dense (128 units): Performs classification reasoning using the extracted features.
        layers.Dense(128, activation='relu'),
        
        # Output layer:
        # Dense (5 units): Represents the 5 flower classes.
        # Softmax activation: Outputs probability distribution summing up to 1 over the 5 classes.
        layers.Dense(5, activation='softmax')
    ])
    
    return model

if __name__ == "__main__":
    # Build the model and print the structural summary
    print("Building the Flower Classification CNN Model...")
    model = build_model()
    model.summary()
