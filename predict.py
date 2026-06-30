import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Load the trained model
print("Loading trained model...")
model = tf.keras.models.load_model("flower_classifier.keras")
print("Model loaded successfully!")

# Flower class names (same order used during training)
class_names = ['daisy', 'dandelion', 'roses', 'sunflowers', 'tulips']

# Ask the user for an image path
image_path = input("Enter the path of the flower image: ")

# Load and preprocess the image
img_height = 180
img_width = 180

img = tf.keras.utils.load_img(
    image_path,
    target_size=(img_height, img_width)
)

img_array = tf.keras.utils.img_to_array(img)
img_array = img_array / 255.0          # Normalize
img_array = tf.expand_dims(img_array, 0)  # Add batch dimension

# Make prediction
predictions = model.predict(img_array, verbose=0)

score = tf.nn.softmax(predictions[0])

predicted_class = class_names[np.argmax(score)]
confidence = 100 * np.max(score)

# Display the image
plt.imshow(img)
plt.axis("off")
plt.title(f"Prediction: {predicted_class}\nConfidence: {confidence:.2f}%")
plt.show()

# Print prediction
print("\nPrediction Results")
print("------------------")
print(f"Predicted Flower : {predicted_class}")
print(f"Confidence       : {confidence:.2f}%")