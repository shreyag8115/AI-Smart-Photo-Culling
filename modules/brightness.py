import cv2  # type: ignore[import-not-found]  # pylint: disable=import-error

# Step 1: Read image
image = getattr(cv2, "imread")("images/photo.jpg")

# Step 2: Check image
if image is None:
    print("Image not found!")

else:

    # Step 3: Convert into grayscale
    gray = getattr(cv2, "cvtColor")(
        image,
        getattr(cv2, "COLOR_BGR2GRAY")
    )

    # Step 4: Calculate average brightness
    brightness = gray.mean()

    print("Brightness Score:", brightness)

    # Step 5: Check brightness
    if brightness < 80:
        print("Result: Dark Image")

    elif brightness > 180:
        print("Result: Overexposed Image")

    else:
        print("Result: Normal Brightness")

    # Step 6: Display image
    getattr(cv2, "imshow")("Photo", image)

    getattr(cv2, "waitKey")(0)
    getattr(cv2, "destroyAllWindows")()