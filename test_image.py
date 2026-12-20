try:
    import importlib

    cv2 = importlib.import_module("cv2")
except ImportError as exc:
    raise SystemExit("OpenCV is missing. Install it with: python -m pip install opencv-python") from exc

# Read image
image = getattr(cv2, "imread")("images/photo.jpg")

# Check image
if image is None:
    print("Image not found!")

else:
    print("Image successfully loaded!")

    # Display image
    getattr(cv2, "imshow")("My First Image", image)

    # Wait for key press
    getattr(cv2, "waitKey")(0)

    # Close window
    getattr(cv2, "destroyAllWindows")()