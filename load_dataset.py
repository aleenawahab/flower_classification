import pathlib
import tensorflow as tf

def load_and_inspect_dataset():
    # 1. Automatically download the TensorFlow Flowers Dataset using tf.keras.utils.get_file()
    # untar=True will extract the tar.gz archive automatically.
    dataset_url = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
    print("Downloading and extracting TensorFlow Flowers Dataset...")
    data_dir = tf.keras.utils.get_file('flower_photos', origin=dataset_url, untar=True)
    
    # Convert data_dir string to a pathlib.Path object for easy file system operations
    data_dir = pathlib.Path(data_dir)
    # The tar file extracts into a nested folder structure: flower_photos/flower_photos/
    if (data_dir / 'flower_photos').exists() and (data_dir / 'flower_photos').is_dir():
        data_dir = data_dir / 'flower_photos'
    print(f"Dataset downloaded/extracted to: {data_dir}\n")

    # 2. Count and print the total number of images (ending with .jpg)
    image_count = len(list(data_dir.glob('*/*.jpg')))
    print(f"Total number of images: {image_count}")

    # 3. Print the names of the five flower classes
    # The class names are the names of the directories immediately inside the data_dir,
    # excluding any configuration or licensing files (e.g. LICENSE.txt).
    flower_classes = sorted([item.name for item in data_dir.glob('*') if item.is_dir()])
    print(f"Flower classes found: {flower_classes}")

    # 4. Print the number of images in each class
    print("\nImage distribution per class:")
    for flower_class in flower_classes:
        class_images = len(list(data_dir.glob(f'{flower_class}/*.jpg')))
        print(f" - {flower_class}: {class_images} images")

if __name__ == "__main__":
    load_and_inspect_dataset()
