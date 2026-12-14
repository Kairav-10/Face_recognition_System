import cv2
import numpy as np
import json
import os
from datetime import datetime
from tkinter import simpledialog
import tkinter as tk

# Webcam initialization
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

# Paths for storage and images
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STORAGE_PATH = os.path.join(BASE_DIR, 'storage')
IMAGES_PATH = os.path.join(STORAGE_PATH, 'images')
CONFIG_PATH = os.path.join(STORAGE_PATH, 'config')
PEOPLE_DATABASE_PATH = os.path.join(STORAGE_PATH, 'people_database.json')
CASCADE_PATH = os.path.join(BASE_DIR, 'haarcascade_frontalface_default.xml')

# Create directories if they don't exist
for path in [IMAGES_PATH, CONFIG_PATH]:
    if not os.path.exists(path):
        os.makedirs(path)

# Check if the people database file exists, if not create it
if not os.path.exists(PEOPLE_DATABASE_PATH):
    with open(PEOPLE_DATABASE_PATH, 'w') as db_file:
        json.dump({}, db_file)

# Load existing database
with open(PEOPLE_DATABASE_PATH, 'r') as db_file:
    people_database = json.load(db_file)

# Load the existing configuration settings for webcam
CONFIG_FILE = os.path.join(CONFIG_PATH, 'webcam_config.json')
params = {
    'blur_amount': 15,
    'edge_thresh1': 100,
    'edge_thresh2': 200,
    'brightness': 85
}

# Load configuration settings
def save_config(effect_mode):
    config = {
        "last_effect": effect_mode,
        "parameters": params
    }
    with open(CONFIG_FILE, 'w') as f:
        json.dump(config, f)

def load_config():
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, 'r') as f:
            config = json.load(f)
            if 'parameters' in config:
                params.update(config['parameters'])
            return config
    return {"last_effect": 0}

# Load configuration
config = load_config()
effect_mode = config.get("last_effect", 0)

# Train the recognizer with the saved images
recognizer = cv2.face.LBPHFaceRecognizer_create()

# Prepare training data for face recognition
def prepare_training_data():
    faces = []
    labels = []
    label_to_name = {}
    label_counter = 0
    
    for person_name, paths in people_database.items():
        # Handle string path (old format) or list of paths (new format)
        if isinstance(paths, str):
            paths = [paths]
            
        has_valid_face = False
        for path in paths:
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
            if img is not None:
                # Detect face in the training image
                face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
                faces_detected = face_cascade.detectMultiScale(img, 1.1, 4)
                
                for (x, y, w, h) in faces_detected:
                    face_roi = img[y:y+h, x:x+w]
                    # Resize face ROI to a standard size
                    face_roi = cv2.resize(face_roi, (100, 100))
                    faces.append(face_roi)
                    labels.append(label_counter)
                    has_valid_face = True
        
        if has_valid_face:
            label_to_name[label_counter] = person_name
            label_counter += 1
    
    return faces, labels, label_to_name

# Initialize face recognition only if there are training images
faces, labels, label_to_name = prepare_training_data()
if len(faces) > 0:
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
else:
    recognizer = None
    print("No training data available. Face recognition will be disabled.")

cv2.namedWindow('Controls')
cv2.createTrackbar('Blur', 'Controls', params['blur_amount'], 50, lambda x: None)
cv2.createTrackbar('Edge Threshold', 'Controls', params['edge_thresh1'], 200, lambda x: None)
cv2.createTrackbar('Brightness', 'Controls', params['brightness'], 100, lambda x: None)

print("Window Controls:")
print("- Click on the webcam window to activate it")
print("- Press 1-4 for different effects")
print("- Press 's' to save image")
print("- Press 'q' to quit")
print("- Press 'd' to open dashboard")

while True:
    ret, frame = cap.read()
    
    if not ret:
        print("Failed to grab frame")
        break
    
    # Update parameters from trackbars
    params['blur_amount'] = max(1, cv2.getTrackbarPos('Blur', 'Controls'))
    params['edge_thresh1'] = cv2.getTrackbarPos('Edge Threshold', 'Controls')
    params['brightness'] = cv2.getTrackbarPos('Brightness', 'Controls') - 50
    
    # Apply brightness adjustment
    frame = cv2.add(frame, np.array([params['brightness']]))
    display_frame = frame.copy()

    # Convert the frame to grayscale for face detection and recognition
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Only proceed with face detection if recognizer is trained
    if recognizer is not None:
        # Detect faces in the frame
        face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
        faces_detected = face_cascade.detectMultiScale(gray_frame, 1.1, 4)
        
        # Loop over the detected faces
        for (x, y, w, h) in faces_detected:
            face_roi = cv2.resize(gray_frame[y:y+h, x:x+w], (100, 100))
            try:
                label, confidence = recognizer.predict(face_roi)
                if label in label_to_name:  # Ensure label is valid
                    name = label_to_name[label]
                    confidence_text = f"Confidence: {confidence:.2f}"
                    
                    cv2.rectangle(display_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(display_frame, f"Name: {name}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
                    cv2.putText(display_frame, confidence_text, (x, y+h+30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)
            except Exception as e:
                print(f"Recognition error: {e}")

    # Apply selected effect
    if effect_mode == 1:
        display_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
        display_frame = cv2.cvtColor(display_frame, cv2.COLOR_GRAY2BGR)
    elif effect_mode == 2:
        display_frame = cv2.Canny(display_frame, params['edge_thresh1'], params['edge_thresh2'])
        display_frame = cv2.cvtColor(display_frame, cv2.COLOR_GRAY2BGR)
    elif effect_mode == 3:
        display_frame = cv2.GaussianBlur(display_frame, (params['blur_amount']*2+1, params['blur_amount']*2+1), 0)

    # Display mode text
    mode_text = ["Normal Mode", "Grayscale", "Edge Detection", "Blur"][effect_mode]
    help_text = "1-4: Effects | Q: Quit | S: Save"
    cv2.putText(display_frame, mode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(display_frame, help_text, (10, display_frame.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Display the frame
    cv2.imshow('Webcam Effects', display_frame)

    # Keypress events
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        save_config(effect_mode)
        break
    elif key == ord('1'):
        effect_mode = 0
    elif key == ord('2'):
        effect_mode = 1
    elif key == ord('3'):
        effect_mode = 2
    elif key == ord('4'):
        effect_mode = 3
    elif key == ord('s'):
        root = tk.Tk()
        root.withdraw()
        
        person_name = simpledialog.askstring("Input", "Enter person's name:")
        
        if person_name:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f'{person_name}_{timestamp}.jpg'
            filepath = os.path.join(IMAGES_PATH, filename)
            
            # Save the full frame
            cv2.imwrite(filepath, frame)
            
            # Update database
            if person_name in people_database:
                if isinstance(people_database[person_name], list):
                    people_database[person_name].append(filepath)
                else:
                    people_database[person_name] = [people_database[person_name], filepath]
            else:
                people_database[person_name] = [filepath]
                
            with open(PEOPLE_DATABASE_PATH, 'w') as db_file:
                json.dump(people_database, db_file)
            
            # Retrain the recognizer with all data
            faces, labels, label_to_name = prepare_training_data()
            if len(faces) > 0:
                recognizer = cv2.face.LBPHFaceRecognizer_create()
                recognizer.train(faces, np.array(labels))
                print(f"Image saved and recognizer retrained with {len(faces)} faces")
            else:
                print("Image saved but no faces detected for training")
        
        root.destroy()

cap.release()
cv2.destroyAllWindows()