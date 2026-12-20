import importlib

cv2 = importlib.import_module("cv2")

# Step 1: Read image
image = getattr(cv2, "imread")("images/blurrry.jpg")

# Step 2: Check image
if image is None:
    print("Image not found!")

else:

    # Step 3: Convert image into grayscale
    gray = getattr(cv2, "cvtColor")(
        image,
        getattr(cv2, "COLOR_BGR2GRAY")
    )

    # Step 4: Calculate Laplacian
    laplacian = getattr(cv2, "Laplacian")(
        gray,
        getattr(cv2, "CV_64F")
    )

    # Step 5: Calculate variance
    sharpness = laplacian.var()

    print("Sharpness Score:", sharpness)

    # Step 6: Check image quality
    if sharpness < 100:
        print("Result: Image is Blurry")

    else:
        print("Result: Image is Sharp")

    # Step 7: Display image
    getattr(cv2, "imshow")("Photo", image)
    
    getattr(cv2, "waitKey")(0)
    getattr(cv2, "destroyAllWindows")()