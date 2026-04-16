import os
from PIL import Image
import concurrent.futures
import tqdm

def preprocess_images(source_dir, dest_dir, size=(256, 256)):
    """
    Resizes images from source_dir to size and saves them in dest_dir.
    """
    if not os.path.exists(dest_dir):
        os.makedirs(dest_dir)

    # Get a list of all images
    valid_extensions = ('.jpg', '.jpeg', '.png')
    image_files = [f for f in os.listdir(source_dir) if f.lower().endswith(valid_extensions)]
    
    print(f"Found {len(image_files)} images to process in {source_dir}")

    # Process single image
    def process_single_image(filename):
        src_path = os.path.join(source_dir, filename)
        
        # Ensure destination filename keeps original name but is a standard .jpg
        base_name = os.path.splitext(filename)[0]
        dest_filename = f"{base_name}.jpg"
        dest_path = os.path.join(dest_dir, dest_filename)
        
        # Skip if already preprocessed
        if os.path.exists(dest_path):
            return True

        try:
            with Image.open(src_path) as img:
                # Convert to RGB to ensure no RGBA/alpha channel issues
                img = img.convert('RGB')
                
                # Resize using Lanczos for best quality downsampling
                img = img.resize(size, Image.Resampling.LANCZOS)
                
                # Save as high quality JPEG
                img.save(dest_path, "JPEG", quality=95)
                return True
        except Exception as e:
            print(f"Error processing {filename}: {e}")
            return False

    # Process in parallel for speed
    success_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        # Map with tqdm for progress bar
        results = list(tqdm.tqdm(
            executor.map(process_single_image, image_files),
            total=len(image_files),
            desc="Resizing images"
        ))
        success_count = sum(1 for r in results if r)

    print(f"\nSuccessfully resized {success_count} / {len(image_files)} images.")
    print(f"Saved to: {dest_dir}")

if __name__ == "__main__":
    SOURCE = r"c:\Users\peter\OneDrive\Desktop\main project\main project\visual search e commerce with dataset deep fashion 2 resized\archive (1)\fashion-dataset\images"
    DEST = r"c:\Users\peter\OneDrive\Desktop\main project\main project\visual search e commerce with dataset deep fashion 2 resized\New Dataset Resized 256"
    
    preprocess_images(SOURCE, DEST)
