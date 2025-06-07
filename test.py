import cv2
import os

# Folder path where your image frames are stored
image_folder = "frames"
output_video = "output_video.mp4"

# Get all image filenames from the folder, sorted in order (important)
images = [img for img in os.listdir(image_folder) if img.endswith(".png")]
images.sort()  # Ensuring that the images are in the correct order

# Read the first image to get the dimensions for the video
first_image = cv2.imread(os.path.join(image_folder, images[0]))
height, width, layers = first_image.shape

# Create a VideoWriter object to save the video (output_video.mp4)
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # Codec for mp4
fps = 30  # Frames per second (adjust as needed)

out = cv2.VideoWriter(output_video, fourcc, fps, (width, height))

# Loop through the images and write them to the video
for image in images:
    img_path = os.path.join(image_folder, image)
    img = cv2.imread(img_path)

    # Resize image if necessary (optional, to ensure consistency in size)
    img = cv2.resize(img, (width, height))

    # Write frame to video
    out.write(img)

# Release the VideoWriter object and close any open windows
out.release()
cv2.destroyAllWindows()

print(f"Video saved as {output_video}")
