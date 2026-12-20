import importlib

try:
    cv2 = importlib.import_module("cv2")
except ModuleNotFoundError as exc:
    if exc.name != "cv2":
        raise
    raise SystemExit(
        "OpenCV is not installed in this Python environment. "
        "Install it with: python -m pip install opencv-python"
    ) from exc

# Step 1: Read image
image = cv2.imread("images/face.jpg")  # pylint: disable=no-member

if image is None:
    print("Image not found!")

else:

    # Step 2: Convert into grayscale
    gray = cv2.cvtColor(  # pylint: disable=no-member
        image,
        cv2.COLOR_BGR2GRAY  # pylint: disable=no-member
    )

    # Step 3: Load face detection model
    face_cascade = cv2.CascadeClassifier(  # pylint: disable=no-member
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    # Step 4: Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    # Step 5: Count faces
    print("Total Faces Detected:", len(faces))

    # Step 6: Draw rectangles around faces
    for (x, y, w, h) in faces:

        cv2.rectangle(  # pylint: disable=no-member
            image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

    # Step 7: Display result
    cv2.imshow("Face Detection", image)  # pylint: disable=no-member

    cv2.waitKey(0)  # pylint: disable=no-member
    cv2.destroyAllWindows()  # pylint: disable=no-member