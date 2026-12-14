import tkinter as tk
from tkinter import ttk
import cv2
import PIL.Image, PIL.ImageTk
import json
import os
from datetime import datetime
import numpy as np

class WebcamDashboard:
    def __init__(self, window):
        self.window = window
        self.window.title("Webcam Effects Dashboard")
        
        # Paths for storage and images
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        self.storage_path = os.path.join(self.base_dir, 'storage')
        self.images_path = os.path.join(self.storage_path, 'images')
        self.people_database_path = os.path.join(self.storage_path, 'people_database.json')
        self.cascade_path = os.path.join(self.base_dir, "haarcascade_frontalface_default.xml")
        
        # Create directories if they don't exist
        if not os.path.exists(self.images_path):
            os.makedirs(self.images_path)
            
        # Initialize database
        self.people_database = {}
        self.load_database()
        
        # Initialize face recognition
        self.recognizer = None
        self.label_to_name = {}
        self.train_recognizer()
        
        # Create main containers
        self.top_frame = ttk.Frame(window)
        self.top_frame.pack(side="top", fill="x", padx=5, pady=5)
        
        self.main_frame = ttk.Frame(window)
        self.main_frame.pack(expand=True, fill="both", padx=5, pady=5)
        
        # Create widgets
        self.setup_controls()
        self.setup_display()
        
        # Initialize webcam
        self.cap = cv2.VideoCapture(0)
        self.effect_mode = 0
        self.update()
    
    def setup_controls(self):
        # Effect buttons
        effects_frame = ttk.LabelFrame(self.top_frame, text="Effects")
        effects_frame.pack(side="left", padx=5)
        
        ttk.Button(effects_frame, text="Normal", command=lambda: self.change_effect(0)).pack(side="left", padx=2)
        ttk.Button(effects_frame, text="Grayscale", command=lambda: self.change_effect(1)).pack(side="left", padx=2)
        ttk.Button(effects_frame, text="Edge", command=lambda: self.change_effect(2)).pack(side="left", padx=2)
        ttk.Button(effects_frame, text="Blur", command=lambda: self.change_effect(3)).pack(side="left", padx=2)
        
        # Control sliders
        controls_frame = ttk.LabelFrame(self.main_frame, text="Controls")
        controls_frame.pack(side="right", fill="y", padx=5)
        
        self.blur_var = tk.IntVar(value=15)
        self.edge_var = tk.IntVar(value=100)
        self.brightness_var = tk.IntVar(value=50)
        
        ttk.Label(controls_frame, text="Blur:").pack()
        ttk.Scale(controls_frame, from_=1, to=50, variable=self.blur_var).pack()
        
        ttk.Label(controls_frame, text="Edge Threshold:").pack()
        ttk.Scale(controls_frame, from_=0, to=200, variable=self.edge_var).pack()
        
        ttk.Label(controls_frame, text="Brightness:").pack()
        ttk.Scale(controls_frame, from_=0, to=100, variable=self.brightness_var).pack()
        
        # Save button
        ttk.Button(controls_frame, text="Save Image", command=self.save_image).pack(pady=5)
        
        # Register Face button
        ttk.Button(controls_frame, text="Register Face", command=self.register_face).pack(pady=5)
    
    def setup_display(self):
        self.display_label = ttk.Label(self.main_frame)
        self.display_label.pack(side="left", expand=True, fill="both")
    
    def change_effect(self, mode):
        self.effect_mode = mode
    
    def save_image(self):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'webcam_{timestamp}.jpg'
        base_dir = os.path.dirname(os.path.abspath(__file__))
        captured_dir = os.path.join(base_dir, 'captured_images')
        save_path = os.path.join(captured_dir, filename)
        
        if not os.path.exists(captured_dir):
            os.makedirs(captured_dir)
            
        cv2.imwrite(save_path, self.current_frame)
        print(f"Image saved as {save_path}")
    
    def update(self):
        ret, frame = self.cap.read()
        if ret:
            self.raw_frame = frame.copy()
            # Apply effects
            processed_frame = self.apply_effects(frame)
            
            # Apply face recognition overlay
            self.current_frame = self.recognize_faces(processed_frame)
            
            # Convert to PhotoImage
            image = cv2.cvtColor(self.current_frame, cv2.COLOR_BGR2RGB)
            image = PIL.Image.fromarray(image)
            photo = PIL.ImageTk.PhotoImage(image=image)
            
            self.display_label.configure(image=photo)
            self.display_label.image = photo
        
        self.window.after(10, self.update)
    
    def apply_effects(self, frame):
        # Apply brightness
        brightness = self.brightness_var.get() - 50
        frame = cv2.add(frame, np.array([brightness]))
        
        # Apply selected effect
        if self.effect_mode == 0:
            return frame
        elif self.effect_mode == 1:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        elif self.effect_mode == 2:
            edges = cv2.Canny(frame, self.edge_var.get(), self.edge_var.get() * 2)
            return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        elif self.effect_mode == 3:
            blur_amount = self.blur_var.get() * 2 + 1
            return cv2.GaussianBlur(frame, (blur_amount, blur_amount), 0)
        
        return frame

    def load_database(self):
        if os.path.exists(self.people_database_path):
            try:
                with open(self.people_database_path, 'r') as db_file:
                    self.people_database = json.load(db_file)
            except Exception as e:
                print(f"Error loading database: {e}")
                self.people_database = {}
        else:
            try:
                with open(self.people_database_path, 'w') as db_file:
                    json.dump({}, db_file)
            except Exception as e:
                print(f"Error creating database file: {e}")
            self.people_database = {}

    def train_recognizer(self):
        faces = []
        labels = []
        self.label_to_name = {}
        label_counter = 0
        
        for person_name, paths in self.people_database.items():
            if isinstance(paths, str):
                paths = [paths]
                
            has_valid_face = False
            for path in paths:
                img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    face_cascade = cv2.CascadeClassifier(self.cascade_path)
                    faces_detected = face_cascade.detectMultiScale(img, 1.1, 4)
                    
                    for (x, y, w, h) in faces_detected:
                        face_roi = cv2.resize(img[y:y+h, x:x+w], (100, 100))
                        faces.append(face_roi)
                        labels.append(label_counter)
                        has_valid_face = True
            
            if has_valid_face:
                self.label_to_name[label_counter] = person_name
                label_counter += 1
                
        if len(faces) > 0:
            self.recognizer = cv2.face.LBPHFaceRecognizer_create()
            self.recognizer.train(faces, np.array(labels))
            print(f"Recognizer trained with {len(faces)} faces for {len(self.label_to_name)} people.")
        else:
            self.recognizer = None
            print("No training data available. Face recognition will be disabled.")

    def recognize_faces(self, frame):
        if self.recognizer is None:
            return frame
            
        annotated_frame = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        face_cascade = cv2.CascadeClassifier(self.cascade_path)
        faces_detected = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        for (x, y, w, h) in faces_detected:
            face_roi = cv2.resize(gray[y:y+h, x:x+w], (100, 100))
            try:
                label, confidence = self.recognizer.predict(face_roi)
                if label in self.label_to_name:
                    name = self.label_to_name[label]
                    confidence_text = f"Confidence: {confidence:.2f}"
                    
                    cv2.rectangle(annotated_frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(annotated_frame, f"Name: {name}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    cv2.putText(annotated_frame, confidence_text, (x, y+h+30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            except Exception as e:
                print(f"Recognition error: {e}")
                
        return annotated_frame

    def register_face(self):
        from tkinter import simpledialog, messagebox
        
        person_name = simpledialog.askstring("Register Face", "Enter person's name:")
        if not person_name:
            return
            
        person_name = person_name.strip()
        if not person_name:
            return
            
        gray = cv2.cvtColor(self.raw_frame, cv2.COLOR_BGR2GRAY)
        face_cascade = cv2.CascadeClassifier(self.cascade_path)
        faces_detected = face_cascade.detectMultiScale(gray, 1.1, 4)
        
        if len(faces_detected) == 0:
            messagebox.showwarning("Warning", "No face detected in the frame! Please position yourself clearly and try again.")
            return
            
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'{person_name}_{timestamp}.jpg'
        filepath = os.path.join(self.images_path, filename)
        
        cv2.imwrite(filepath, self.raw_frame)
        
        if person_name in self.people_database:
            if isinstance(self.people_database[person_name], list):
                self.people_database[person_name].append(filepath)
            else:
                self.people_database[person_name] = [self.people_database[person_name], filepath]
        else:
            self.people_database[person_name] = [filepath]
            
        try:
            with open(self.people_database_path, 'w') as db_file:
                json.dump(self.people_database, db_file)
        except Exception as e:
            print(f"Error saving database: {e}")
            
        self.train_recognizer()
        messagebox.showinfo("Success", f"Successfully registered face for '{person_name}'!")

if __name__ == "__main__":
    root = tk.Tk()
    app = WebcamDashboard(root)
    root.mainloop()