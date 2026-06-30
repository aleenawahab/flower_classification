import tensorflow as tf
# 1. Import the preprocessing pipeline function
from preprocess_dataset import get_preprocessed_datasets
# 2. Import the build_model function
from model import build_model
from plot_results import plot_history

def run_training():
    # Load the preprocessed datasets (80% train, 20% validation)
    print("Loading preprocessed training and validation datasets...")
    train_ds, val_ds = get_preprocessed_datasets()
    
    # 3. Build the CNN model
    print("Building the CNN model...")
    model = build_model()
    
    # 4. Compile the model
    # - Optimizer: Adam (standard adaptive gradient descent algorithm)
    # - Loss: SparseCategoricalCrossentropy (used because label indexes are integers, not one-hot vectors)
    # - Metrics: Accuracy (tracks classification correctness rate)
    print("Compiling the model...")
    model.compile(
        optimizer='adam',
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=['accuracy']
    )
    
    # 5. Train the model for 10 epochs
    # 6. Store the training history in a variable named `history`
    epochs = 10
    print(f"Starting model training for {epochs} epochs...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs
    )
    
    print("\nTraining Completed successfully!")

    # Save the trained model
    model.save("flower_classifier.keras")
    print("Model saved successfully as flower_classifier.keras")
    
    # Plot training history
    plot_history(history)

    # 7. Print the training and validation accuracy after every epoch
    print("\nEpoch-by-epoch Accuracy Summary:")
    for epoch in range(epochs):
        train_acc = history.history['accuracy'][epoch]
        val_acc = history.history['val_accuracy'][epoch]
        print(f"Epoch {epoch + 1:02d}: Training Accuracy = {train_acc:.4f} | Validation Accuracy = {val_acc:.4f}")

if __name__ == "__main__":
    run_training()
