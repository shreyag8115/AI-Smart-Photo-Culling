import cv2  # type: ignore[import-not-found]  # pylint: disable=import-error

# Read original image
image = cv2.imread("images/photo.jpg")  # pylint: disable=no-member

if image is None:
    print("Image not found!")

else:

    # Create dark image
    dark_image = cv2.convertScaleAbs(  # pylint: disable=no-member
        image,
        alpha=0.5,
        beta=0
    )

    # Create bright image
    bright_image = cv2.convertScaleAbs(  # pylint: disable=no-member
        image,
        alpha=1.5,
        beta=40
    )

    # Convert images into grayscale
    original_gray = cv2.cvtColor(  # pylint: disable=no-member
        image, cv2.COLOR_BGR2GRAY  # pylint: disable=no-member
    )

    dark_gray = cv2.cvtColor(  # pylint: disable=no-member
        dark_image, cv2.COLOR_BGR2GRAY  # pylint: disable=no-member
    )

    bright_gray = cv2.cvtColor(  # pylint: disable=no-member
        bright_image, cv2.COLOR_BGR2GRAY  # pylint: disable=no-member
    )

    # Calculate brightness
    print("Original:", original_gray.mean())
    print("Dark:", dark_gray.mean())
    print("Bright:", bright_gray.mean())

    # Display images
    cv2.imshow("Original", image)  # pylint: disable=no-member
    cv2.imshow("Dark", dark_image)  # pylint: disable=no-member
    cv2.imshow("Bright", bright_image)  # pylint: disable=no-member

    cv2.waitKey(0)  # pylint: disable=no-member
    cv2.destroyAllWindows()  # pylint: disable=no-member