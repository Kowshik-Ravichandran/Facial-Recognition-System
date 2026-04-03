# Facial Recognition System

A complete end-to-end Facial Recognition System built with Python, OpenCV, and the `face_recognition` library. This project is suitable for college AI/ML projects and resumes.

## Features
- **Face Collection**: Capture and save face images using your webcam.
- **Face Encoding**: Extract 128-d embeddings from captured images.
- **Real-time Recognition**: Identify faces through a live webcam stream.
- **Accuracy**: Uses Deep Learning-based embeddings (dlib) for high precision.
- **UI**: Real-time bounding boxes and confidence scores.

## Project Structure
```text
facial-recognition-system/
│
├── dataset/             # Folders for each person's face images
│   ├── person1/
│   ├── person2/
│
├── models/              # Stores serialized face encodings
│   └── encodings.pickle
│
├── src/
│   ├── collect_faces.py # Capture images from webcam
│   ├── encode_faces.py  # Generate embeddings from dataset
│   └── recognize_faces.py # Live recognition from webcam
│
├── requirements.txt     # Python dependencies
└── README.md            # Documentation
```

## Installation Instructions (macOS / MacBook Air)

### 1. Install System Dependencies
`dlib` requires `cmake` and `boost` to be installed on your system. Run the following using Homebrew:
```bash
brew install cmake boost
```

### 2. Set Up Virtual Environment (Recommended)
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Python Dependencies
```bash
pip install -r requirements.txt
```
*Note: Installing `dlib` might take a few minutes as it compiles from source.*

## How to Run

### Step 1: Collect Faces
Collect images for each person you want to recognize.
```bash
python3 src/collect_faces.py
```
- Enter the person's name when prompted.
- Press **'s'** to capture a face frame. (Capture 10-20 images for better accuracy).
- Press **'q'** to quit.

### Step 2: Encode Faces
Process the collected images to generate facial embeddings.
```bash
python3 src/encode_faces.py
```
- This will generate a file `models/encodings.pickle`.

### Step 3: Recognize Faces
Run the real-time recognition script.
```bash
python3 src/recognize_faces.py
```
- The webcam window will open.
- Known faces will have green boxes with their names and confidence scores.
- Unknown faces will have red boxes.
- Press **'q'** to quit.

## Dataset Instructions
To add a new person manually:
1. Create a folder named after the person inside `dataset/`.
2. Place `.jpg` or `.png` images of their face inside.
3. Run `src/encode_faces.py` to update the model.

## Troubleshooting
- **Webcam Access**: Ensure terminal/IDE has permission to access the camera in System Settings.
- **Low FPS**: Recognition is CPU-intensive. Ensure no heavy applications are running in the background.
- **Dlib Installation**: If `pip install dlib` fails, ensure `cmake` is correctly installed.

## License
MIT
