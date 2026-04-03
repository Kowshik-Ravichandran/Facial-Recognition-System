import face_recognition
import cv2
import pickle
import os
import numpy as np

def recognize_faces():
    # Paths
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'encodings.pickle')
    
    # Load the known faces and embeddings
    print("[INFO] Loading encodings...")
    if not os.path.exists(model_path):
        print(f"[ERROR] Encodings file not found at {model_path}. Please run encode_faces.py first.")
        return
        
    with open(model_path, "rb") as f:
        data = pickle.loads(f.read())

    # Initialize webcam
    print("[INFO] Starting video stream...")
    video_capture = cv2.VideoCapture(0)

    while True:
        # Grab a single frame of video
        ret, frame = video_capture.read()
        if not ret:
            break

        # Convert the image from BGR color (OpenCV) to RGB color (face_recognition)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect face locations and encodings
        face_locations = face_recognition.face_locations(rgb_frame, model="hog")
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

        names = []
        confidences = []

        # Loop over each face found in the frame
        for face_encoding in face_encodings:
            # Attempt to match each face in the input image to our known encodings
            matches = face_recognition.compare_faces(data["encodings"], face_encoding, tolerance=0.6)
            name = "Unknown"
            confidence = 0

            # Check if we have a match
            if True in matches:
                # Find the indexes of all matched faces and initialize a dictionary to count
                # the total number of times each face was matched
                matchedIdxs = [i for (i, b) in enumerate(matches) if b]
                counts = {}

                # Loop over the matched indexes and maintain a count for each recognized face
                for i in matchedIdxs:
                    name = data["names"][i]
                    counts[name] = counts.get(name, 0) + 1

                # Determine the recognized face with the largest number of votes
                name = max(counts, key=counts.get)
                
                # Calculate confidence score based on face distance
                face_distances = face_recognition.face_distance(data["encodings"], face_encoding)
                # Smallest distance means best match
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    # Confidence as a percentage (inverse of distance)
                    # 0.6 is typical threshold, so 1 - dist/threshold is a rough confidence
                    dist = face_distances[best_match_index]
                    confidence = max(0, 1 - dist) * 100

            names.append(name)
            confidences.append(confidence)

        # Loop over the recognized faces and results
        for (top, right, bottom, left), name, conf in zip(face_locations, names, confidences):
            # Draw a box around the face
            color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)
            cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

            # Draw a label with a name below the face
            label = f"{name} ({conf:.1f}%)" if name != "Unknown" else name
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, label, (left + 6, bottom - 6), font, 0.5, (255, 255, 255), 1)

        # Display the resulting image
        cv2.imshow('Facial Recognition System', frame)

        # Hit 'q' on the keyboard to quit!
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release handle to the webcam
    video_capture.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    recognize_faces()
