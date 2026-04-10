import os
import cv2
from pathlib import Path
from PIL import Image, UnidentifiedImageError

def clean_images(data_dir):
    data_path = Path(data_dir)
    count = 0
    for file_path in data_path.rglob('*'):
        if file_path.is_file():
            # Skip hidden files
            if file_path.name.startswith('.'):
                print(f"Removing {file_path} (Hidden file)")
                os.remove(file_path)
                count += 1
                continue
            
            try:
                # Try to open with PIL to check color channels/mode
                try:
                    img = Image.open(file_path)
                    mode = img.mode
                    if mode in ['P']:
                        print(f"Removing {file_path} (Paletted mode, converts poorly to some TF ops)")
                        # Actually let's just see if tensorflow throws exceptions. P mode is sometimes problematic, 
                        # but TF error said 'was 2' which often means 'LA' (Luminance + Alpha) mode.
                    if mode == 'LA':
                        print(f"Removing {file_path} (Unsupported mode: {mode})")
                        os.remove(file_path)
                        count += 1
                        continue
                except UnidentifiedImageError:
                    print(f"Removing {file_path} (Cannot be identified by PIL)")
                    os.remove(file_path)
                    count += 1
                    continue
                
                # Check for other corruptions or 2-channel formats
                cv_img = cv2.imread(str(file_path), cv2.IMREAD_UNCHANGED)
                if cv_img is None:
                    print(f"Removing {file_path} (cv2 cannot read)")
                    os.remove(file_path)
                    count += 1
                    continue
                if len(cv_img.shape) == 3 and cv_img.shape[2] == 2:
                    print(f"Removing {file_path} (2 channels)")
                    os.remove(file_path)
                    count += 1
                    continue
                    
            except Exception as e:
                print(f"Removing {file_path} (Exception: {e})")
                os.remove(file_path)
                count += 1
    print(f"Total removed: {count}")

if __name__ == '__main__':
    clean_images('data')
