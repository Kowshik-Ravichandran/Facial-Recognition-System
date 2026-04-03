import cv2
import os
import sys

def collect_faces():
    # Load the Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    # Get the person's name
    person_name = input("Enter the name of the person: ").strip().replace(" ", "_").lower()
    if not person_name:
        print("Name cannot be empty!")
        return

    # Create the directory for the person if it doesn't exist
    dataset_path = os.path.join(os.path.dirname(__file__), '..', 'dataset', person_name)
    if not os.path.exists(dataset_path):
        os.makedirs(dataset_path)
        print(f"Created directory: {dataset_path}")
    else:
        print(f"Directory already exists: {dataset_path}")

    # Initialize the webcam
    video_capture = cv2.VideoCapture(0)

    if not video_capture.isOpened():
        print("Could not open webcam. Please check permissions.")
        return

    print(f"\nStarting face collection for: {person_name}")
    print("Instructions:")
    print("1. Look directly at the camera.")
    print("2. Move your head slightly for different angles.")
    print("3. Press 's' to save a frame (capture face).")
    print("4. Press 'q' to quit.")

    count = 0
    while True:
        # Capture frame-by-frame
        ret, frame = video_capture.read()
        if not ret:
            print("Failed to grab frame.")
            break

        # Convert to grayscale for Haar Cascade
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect faces
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(100, 100)
        )

        # Draw a rectangle around the faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, "Face Detected", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # Display the resulting frame
        cv2.imshow('Face Collector', frame)

        key = cv2.waitKey(1) & 0xFF

        # Save the captured face
        if key == ord('s'):
            if len(faces) == 0:
                print("No face detected! Try again.")
                continue
            
            # If multiple faces, save the first one (assuming only one person is being enrolled)
            (x, y, w, h) = faces[0]
            face_img = frame[y:y+h, x:x+w]
            
            count += 1
            filename = os.path.join(dataset_path, f"{person_name}_{count}.jpg")
            cv2.imwrite(filename, face_img)
            print(f"Saved: {filename}")

        # Quit the loop
        elif key == ord('q'):
            break

    # Release the capture and close windows
    video_capture.release()
    cv2.destroyAllWindows()
    print(f"\nFinished! Collected {count} images for {person_name}.")

if __name__ == "__main__":
    collect_faces()
