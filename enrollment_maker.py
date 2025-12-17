import cv2
import face_recognition
import pickle
import numpy as np
import os
import time

# Database file ka naam jismein encodings save honge
ENCODING_FILE = 'face_encodings.pkl'

print("=== ENROLLMENT MAKER DEBUG MODE ===")
print("Script started...")

def save_encoding(data):
    """Encodings ko pickle file mein save karta hai."""
    print(f"Saving encoding for {data['name']}...")
    if os.path.exists(ENCODING_FILE):
        with open(ENCODING_FILE, 'rb') as f:
            existing_data = pickle.load(f)
    else:
        existing_data = []

    existing_data.append(data)

    with open(ENCODING_FILE, 'wb') as f:
        pickle.dump(existing_data, f)

    print(f"\n✅ SUCCESS: Encoding for {data['name']} (ID: {data['id']}) saved successfully!")

def enroll_new_student():
    """Naye student ko enroll karta hai."""
    print("Starting enrollment process...")

    print("Prompting for student name...")
    name = input("Student ka pura Naam daalein (e.g., Khushi Sharma): ").strip()
    print(f"Name entered: '{name}'")

    print("Prompting for enrollment ID...")
    enrollment_id = input("Student ka Enrollment No. daalein (e.g., E101): ").strip()
    print(f"ID entered: '{enrollment_id}'")

    if not name or not enrollment_id:
        print("Naam aur Enrollment No. zaroori hain.")
        return

    print("Opening webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Webcam nahi khul paaya.")
        return

    print("\n--- Enrollment Shuru ---")
    print("Camera ke saamne 10 seconds tak dekhte rahein...")

    face_encodings_list = []
    capture_start_time = time.time()

    while time.time() - capture_start_time < 10:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Smaller frame for faster detection
        small_frame = cv2.resize(rgb_frame, (0, 0), fx=0.25, fy=0.25)

        face_locations = face_recognition.face_locations(small_frame)
        
        if face_locations:
            # Get encoding from the first detected face
            encoding = face_recognition.face_encodings(small_frame, face_locations)[0]
            face_encodings_list.append(encoding)
            
            # Display status
            cv2.putText(frame, f"Capturing: {len(face_encodings_list)} encodings...", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Draw box around the face
            top, right, bottom, left = [coord * 4 for coord in face_locations[0]]
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

        else:
            cv2.putText(frame, "Face not found. Please look at the camera.", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow('Enrollment - Press Q to quit early', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    if len(face_encodings_list) < 5:
        print("\n❌ FAILED: Kam encodings capture hue. Please try again.")
        return

    # Average the captured encodings for a robust result
    mean_encoding = np.mean(face_encodings_list, axis=0)

    student_data = {
        'name': name,
        'id': enrollment_id,
        'encoding': mean_encoding
    }
    
    save_encoding(student_data)

if __name__ == "__main__":
    enroll_new_student()