import pathlib
import matplotlib
# Use the non-GUI 'Agg' backend to prevent the script from hanging on plt.show()
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf

def load_and_visualize():
    print("[1/6] Resolving dataset path...")
    dataset_url = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
    data_dir = tf.keras.utils.get_file('flower_photos', origin=dataset_url, untar=True)
    data_dir = pathlib.Path(data_dir)
    
    if (data_dir / 'flower_photos').exists() and (data_dir / 'flower_photos').is_dir():
        data_dir = data_dir / 'flower_photos'
    print(f"Dataset path resolved: {data_dir}")

    # Set parameters for loading the dataset
    batch_size = 32
    img_height = 180
    img_width = 180

    print("[2/6] Loading dataset and splitting into 80% train / 20% validation...")
    train_ds, val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="both",
        seed=123,
        image_size=(img_height, img_width),
        batch_size=batch_size
    )
    print("Dataset successfully split and loaded.")

    # 3. Print Training and Validation Dataset size (in batches)
    print("[3/6] Printing dataset details...")
    print(f"Training batches: {len(train_ds)}")
    print(f"Validation batches: {len(val_ds)}")
    
    # 4. Print Class Names
    class_names = train_ds.class_names
    print(f"Class names: {class_names}")

    # 5. Display a 3x3 grid of sample flower images
    print("[4/6] Creating the 3x3 visualization grid...")
    plt.figure(figsize=(10, 10))
    for images, labels in train_ds.take(1):
        for i in range(9):
            plt.subplot(3, 3, i + 1)
            plt.imshow(images[i].numpy().astype("uint8"))
            plt.title(class_names[labels[i]])
            plt.axis("off")
    print("Visualization grid created in memory.")
    
    # Save the sample grid as an image file
    print("[5/6] Saving the visualization grid to 'sample_flowers.png'...")
    plt.savefig('sample_flowers.png')
    print("Saved sample visualization grid to 'sample_flowers.png'")
    
    # Show the plot window (non-blocking under Agg backend, acts as a no-op)
    print("[6/6] Calling plt.show()...")
    plt.show()
    print("plt.show() finished successfully.")

if __name__ == "__main__":
    load_and_visualize()
