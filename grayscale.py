import importlib

cv2 = importlib.import_module("cv2")

# Step 1: Read image
image = getattr(cv2, "imread")("images/photo.jpg")

# Step 2: Check image
if image is None:
    print("Image not found!")

else:
    print("Original Image Loaded")

    # Step 3: Convert image into grayscale
    gray_image = getattr(cv2, "cvtColor")(
        image,
        getattr(cv2, "COLOR_BGR2GRAY")
    )

    # Step 4: Display original image
    getattr(cv2, "imshow")( "Original Image", image)

    # Step 5: Display grayscale image
    getattr(cv2, "imshow")("Grayscale Image", gray_image)

    # Step 6: Wait and close
    getattr(cv2, "waitKey")(0)
    getattr(cv2, "destroyAllWindows")()
    
    height, width = gray_image.shape
    print("Height:", height)
    print("Width:", width)
    print("Pixel Value:", gray_image[0, 0])
   

