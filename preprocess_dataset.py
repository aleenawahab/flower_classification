import pathlib
import tensorflow as tf

def get_preprocessed_datasets(batch_size=32, img_height=180, img_width=180):
    """
    Loads, splits, normalizes, augments, and optimizes the TensorFlow Flowers dataset.
    
    Returns:
        tuple: (train_ds, val_ds) preprocessed tf.data.Dataset objects.
    """
    # 1. Resolve dataset path
    dataset_url = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
    data_dir = tf.keras.utils.get_file('flower_photos', origin=dataset_url, untar=True)
    data_dir = pathlib.Path(data_dir)
    
    if (data_dir / 'flower_photos').exists() and (data_dir / 'flower_photos').is_dir():
        data_dir = data_dir / 'flower_photos'

    # 2. Split dataset into 80% training and 20% validation
    train_ds, val_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.2,
        subset="both",
        seed=123,
        image_size=(img_height, img_width),
        batch_size=batch_size
    )

    # 3. Create Rescaling & Data Augmentation layers
    normalization_layer = tf.keras.layers.Rescaling(1./255)
    data_augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.1),
        tf.keras.layers.RandomZoom(0.1),
    ])

    # 4. Optimize dataset pipelines
    AUTOTUNE = tf.data.AUTOTUNE

    # Preprocessing pipeline for training dataset
    train_ds = train_ds.cache()
    train_ds = train_ds.shuffle(buffer_size=1000)
    train_ds = train_ds.map(lambda x, y: (data_augmentation(x, training=True), y), num_parallel_calls=AUTOTUNE)
    train_ds = train_ds.map(lambda x, y: (normalization_layer(x), y), num_parallel_calls=AUTOTUNE)
    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)

    # Preprocessing pipeline for validation dataset
    val_ds = val_ds.cache()
    val_ds = val_ds.map(lambda x, y: (normalization_layer(x), y), num_parallel_calls=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

    return train_ds, val_ds

def preprocess_and_inspect():
    print("Running dataset preprocessing and inspection...")
    train_ds, val_ds = get_preprocessed_datasets()
    
    # Retrieve a batch to print shapes and verify preprocessing normalization
    for image_batch, label_batch in train_ds.take(1):
        print(f"\nTraining Batch Shapes:")
        print(f" - Images shape: {image_batch.shape} (batch_size, height, width, channels)")
        print(f" - Labels shape: {label_batch.shape} (batch_size,)")
        print(f"\nPixel Value Range Check:")
        print(f" - Min pixel value: {tf.reduce_min(image_batch):.4f}")
        print(f" - Max pixel value: {tf.reduce_max(image_batch):.4f}")
        break

if __name__ == "__main__":
    preprocess_and_inspect()
