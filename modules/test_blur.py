"""Test and compare the sharpness of an image before and after blurring."""

import importlib

cv2 = importlib.import_module("cv2")

# Read original image
image = getattr(cv2, "imread")("images/photo.jpg")

if image is None:
    print("Image not found!")

else:
    # Convert to grayscale
    gray = getattr(cv2, "cvtColor")(image, getattr(cv2, "COLOR_BGR2GRAY"))

    # Calculate original sharpness
    original_score = getattr(cv2, "Laplacian")(
        gray, getattr(cv2, "CV_64F")
    ).var()

    # Apply blur
    blurred = getattr(cv2, "GaussianBlur")(
        image, (21, 21), 0
    )

    # Convert blurred image to grayscale
    blurred_gray = getattr(cv2, "cvtColor")(
        blurred, getattr(cv2, "COLOR_BGR2GRAY")
    )

    # Calculate blurred sharpness
    blurred_score = getattr(cv2, "Laplacian")(
        blurred_gray, getattr(cv2, "CV_64F")
    ).var()

    print("Original Score:", original_score)
    print("Blurred Score:", blurred_score)

    # Display both images
    getattr(cv2, "imshow")("Original Image", image)
    getattr(cv2, "imshow")("Blurred Image", blurred)

    getattr(cv2, "waitKey")(0)
    getattr(cv2, "destroyAllWindows")()