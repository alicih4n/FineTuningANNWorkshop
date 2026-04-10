import os
import tensorflow as tf
from pathlib import Path

def clean_tensorflow_images(data_dir):
    data_path = Path(data_dir)
    count = 0
    for file_path in data_path.rglob('*'):
        if file_path.is_file():
            # Skip hidden files
            if file_path.name.startswith('.'):
                try:
                    os.remove(file_path)
                    print(f"Removed hidden file: {file_path}")
                    count += 1
                except:
                    pass
                continue
            
            try:
                # Use TensorFlow's exact pipeline to try reading the image
                img_raw = tf.io.read_file(str(file_path))
                img = tf.io.decode_image(img_raw, channels=3, expand_animations=False)
                # Just making sure we can shape it
                shape = img.shape
            except Exception as e:
                print(f"TensorFlow Decoding Error on {file_path}:\n{e}")
                print(f"---> Removing {file_path}")
                os.remove(file_path)
                count += 1

    print(f"Total problematic images removed: {count}")

if __name__ == '__main__':
    clean_tensorflow_images('data')
