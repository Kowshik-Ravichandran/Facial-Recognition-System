import face_recognition
import os
import pickle
import cv2

def encode_faces():
    dataset_path = os.path.join(os.path.dirname(__file__), '..', 'dataset')
    model_save_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'encodings.pickle')

    # Initialize lists to hold encodings and labels
    known_encodings = []
    known_names = []

    print("[INFO] Quantifying faces...")
    
    # Loop over the person folders in the dataset
    for person_name in os.listdir(dataset_path):
        person_dir = os.path.join(dataset_path, person_name)
        
        # Skip if it's not a directory
        if not os.path.isdir(person_dir):
            continue

        print(f"[INFO] Processing person: {person_name}")

        # Loop over the images in the person's folder
        for image_name in os.listdir(person_dir):
            image_path = os.path.join(person_dir, image_name)
            
            # Load the image
            image = cv2.imread(image_path)
            if image is None:
                continue
            
            # Convert image from BGR (OpenCV default) to RGB (face_recognition default)
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Detect the (x, y)-coordinates of the bounding boxes corresponding to each face
            # We use 'hog' or 'cnn' (cnn is more accurate but slower, needs GPU usually)
            # Since we cropped faces in collect_faces, the whole image is the face
            # But we still run detection to be sure and get encoding
            boxes = face_recognition.face_locations(rgb_image, model="hog")

            # Compute the facial embedding for the face
            encodings = face_recognition.face_encodings(rgb_image, boxes)

            # Loop over the encodings (there should just be one)
            for encoding in encodings:
                known_encodings.append(encoding)
                known_names.append(person_name)

    # Dump the facial encodings + names to disk
    print(f"[INFO] Serializing encodings to {model_save_path}...")
    data = {"encodings": known_encodings, "names": known_names}
    
    with open(model_save_path, "wb") as f:
        f.write(pickle.dumps(data))
    
    print("[INFO] Done!")

if __name__ == "__main__":
    encode_faces()
