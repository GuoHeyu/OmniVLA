import os
from PIL import Image

def convert_png_to_jpg(directory):
    for filename in os.listdir(directory):
        if filename.lower().endswith('.png'):
            png_path = os.path.join(directory, filename)
            # Extract only the number part from the filename
            base = os.path.splitext(filename)[0]
            number = ''.join(filter(str.isdigit, base))
            if not number:
                continue  # skip if no number found
            jpg_filename = f"{number}.jpg"
            jpg_path = os.path.join(directory, jpg_filename)
            with Image.open(png_path) as img:
                rgb_img = img.convert('RGB')
                rgb_img.save(jpg_path, 'JPEG')


# def a new function that read the jpeg files in the directory and do the rotating and cropping and then save the new images in a new directory, same parent folder but with a new name
def process_images(directory, new_directory):
    if not os.path.exists(new_directory):
        os.makedirs(new_directory)
    
    for filename in os.listdir(directory):
        if filename.lower().endswith('.jpg'):
            img_path = os.path.join(directory, filename)
            with Image.open(img_path) as img:
                # Rotate the image by 90 degrees
                rotated = img.rotate(angle=0, expand=True)
                # Crop the image to a square
                width, height = rotated.size
                x0_rel, x1_rel = 0.20, 0.73
                y0_rel, y1_rel = 0.08, 0.56 # or 0.51

                # Convert to absolute pixel coords
                W, H = rotated.size
                left   = int(x0_rel * W)
                upper  = int(y0_rel * H)
                right  = int(x1_rel * W)
                lower  = int(y1_rel * H)
                cropped = rotated.crop((left, upper, right, lower))

                # Save the processed image in the new directory
                cropped.save(os.path.join(new_directory, filename))

if __name__ == "__main__":
    convert_png_to_jpg('/home/${PC_USER}/.cache/huggingface/lerobot/${HF_USER}/testmmWaveRadar/images/observation.images.top/episode_000000/')
    process_images('/home/${PC_USER}/.cache/huggingface/lerobot/${HF_USER}/testmmWaveRadar/images/observation.images.top/episode_000000/', '/home/${PC_USER}/.cache/huggingface/lerobot/${HF_USER}/testmmWaveRadar/images/observation.images.top/episode_000000_processed')