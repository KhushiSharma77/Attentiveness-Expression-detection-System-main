import cv2
import pandas as pd
import datetime
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import distance as dist
import warnings
import face_recognition
import dlib 
from imutils import face_utils 
import pickle # New Import
import os # New Import
import face_recognition_models

warnings.filterwarnings('ignore')

# --- DeepFace Import (Optional for Expression) ---
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False
    print("WARNING: DeepFace not available - using fallback expression detection (Neutral)")

# --- Liveness and Dlib Setup ---
try:
    predictor = dlib.shape_predictor(face_recognition_models.pose_predictor_model_location())
    (lStart, lEnd) = face_utils.FACIAL_LANDMARKS_IDXS["left_eye"]
    (rStart, rEnd) = face_utils.FACIAL_LANDMARKS_IDXS["right_eye"]
except RuntimeError:
    print("FATAL ERROR: shape_predictor_68_face_landmarks.dat not found. Liveness check will fail.")
    exit()

# --- Configuration and Initialization ---
SECONDS_TO_DISTRACT = 10
WEBCAM_FPS = 30
STRIKE_BUFFER_SECONDS = 5
STRIKE_BUFFER_FRAMES = STRIKE_BUFFER_SECONDS * WEBCAM_FPS
DISTRACTION_THRESHOLD = SECONDS_TO_DISTRACT * WEBCAM_FPS
FACE_DISTANCE_THRESHOLD = 0.6 
YAW_THRESHOLD = 20
PITCH_THRESHOLD = 15

# Liveness Configuration
EYE_AR_THRESH = 0.3      
EYE_AR_CONSEC_FRAMES = 3 
REQUIRED_BLINKS = 2      

# Colors 
# ... (Colors dictionary remains the same) ...

# --- ENROLLMENT (DYNAMIC LOADING) ---
ENCODING_FILE = 'face_encodings.pkl'
known_face_encodings = []
known_face_names = []
known_face_ids = [] # New list for Enrollment ID

if os.path.exists(ENCODING_FILE):
    with open(ENCODING_FILE, 'rb') as f:
        enrolled_data = pickle.load(f)
        
    for data in enrolled_data:
        known_face_encodings.append(data['encoding'])
        known_face_names.append(data['name'])
        known_face_ids.append(data['id'])
    
    print(f"\n✅ Loaded {len(enrolled_data)} known students from {ENCODING_FILE}.")
else:
    print(f"\n--- WARNING: {ENCODING_FILE} not found. Please run enrollment_maker.py first. ---")
    
present_students = set() 
# ---------------------------------------------


# --- Geometry and Expression Functions (Functions remain the same) ---

def eye_aspect_ratio(eye):
    A = dist.euclidean(eye[1], eye[5])
    B = dist.euclidean(eye[2], eye[4])
    C = dist.euclidean(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

def get_head_pose_from_bbox(face_bbox, frame_shape):
    top, right, bottom, left = face_bbox
    frame_h, frame_w = frame_shape[:2]
    
    face_center_x = left + (right - left) / 2.0
    frame_center_x = frame_w / 2.0
    yaw_angle = abs(face_center_x - frame_center_x) / (frame_w / 2.0) * 25.0
    
    face_center_y = top + (bottom - top) / 2.0
    frame_center_y = frame_h / 2.0
    pitch_angle = abs(face_center_y - frame_center_y) / (frame_h / 2.0) * 20.0 

    return yaw_angle, pitch_angle

def classify_expression_deepface_sync(face_region):
    # ... (function body remains the same) ...
    # This is placeholder, copy the function from the previous response if needed.
    return "Neutral", (255, 255, 255)

def classify_expression_from_face(face_region):
    return classify_expression_deepface_sync(face_region)


# --- Main Program (Variables Reset) ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

window_name = 'Attendance & Attentiveness Monitor'
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

# Liveness State Variables (Need to be reset when student changes)
COUNTER = 0
TOTAL_BLINKS = 0
LIVENESS_PASSED = False
current_student_id = None # ID of the student currently being tracked

attentive_frames = 0
total_frames = 0
attentiveness_log = []
distraction_event_counter = 0


print(f"Starting Monitor with a {STRIKE_BUFFER_SECONDS}-second strike buffer...")
print("Press 'q' to quit, 's' to save report and exit.")


while True:
    try:
        ret, frame = cap.read()
        if not ret:
            break

        total_frames += 1
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) 

        # --- ATTENDANCE & FACE RECOGNITION (Optimized) ---
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        # Variables Reset for Frame
        is_attentive_this_frame = False
        recognized_face_bbox = None 
        best_match_name = "Unknown"
        best_match_id = "Unknown" # New ID variable
        current_ear = 0.0 
        
        # Reset Liveness if NO faces are detected (Student left the frame)
        if len(face_encodings) == 0 and current_student_id is not None:
            LIVENESS_PASSED = False
            TOTAL_BLINKS = 0
            COUNTER = 0
            current_student_id = None
        
        if len(face_encodings) > 0:
            
            max_face_area = 0
            
            for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                
                # Scale back coordinates
                top *= 4; right *= 4; bottom *= 4; left *= 4
                
                area = (right - left) * (bottom - top)
                
                # --- Match Face for Attendance ---
                name = "Unknown"
                student_id = "Unknown"
                
                if known_face_encodings:
                    face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                    best_match_index = np.argmin(face_distances)
                    
                    if face_distances[best_match_index] < FACE_DISTANCE_THRESHOLD:
                        name = known_face_names[best_match_index]
                        student_id = known_face_ids[best_match_index] # Get Enrollment ID
                
                # Only track the largest recognized face
                if area > max_face_area:
                    max_face_area = area
                    recognized_face_bbox = (top, right, bottom, left)
                    best_match_name = name 
                    best_match_id = student_id # Store the ID of the largest face
                    
                # Draw temporary BBOX
                cv2.rectangle(frame, (left, top), (right, bottom), (255, 100, 0), 2)
                
                # Display Name and ID
                text_to_display = f"{name} ({student_id})"
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (255, 100, 0), cv2.FILLED)
                cv2.putText(frame, text_to_display, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)

        # --- LIVENESS & ATTENTIVENESS LOGIC ---
        if recognized_face_bbox:
            top, right, bottom, left = recognized_face_bbox
            x, y, w, h = left, top, right - left, bottom - top 

            # Update current_student_id if a new known student appears
            if best_match_name != "Unknown" and current_student_id is None:
                current_student_id = best_match_id
            
            # --- LIVENESS CHECK ---
            
            if best_match_name != "Unknown" and current_student_id == best_match_id:
                
                rect = dlib.rectangle(left, top, right, bottom)
                shape = predictor(gray, rect)
                shape = face_utils.shape_to_np(shape)
                
                # Calculate EAR
                leftEye = shape[lStart:lEnd]
                rightEye = shape[rStart:rEnd]
                leftEAR = eye_aspect_ratio(leftEye)
                rightEAR = eye_aspect_ratio(rightEye)
                current_ear = (leftEAR + rightEAR) / 2.0
                
                if not LIVENESS_PASSED:
                    # Check for blink event
                    if current_ear < EYE_AR_THRESH:
                        COUNTER += 1
                    else:
                        if COUNTER >= EYE_AR_CONSEC_FRAMES:
                            TOTAL_BLINKS += 1
                            if TOTAL_BLINKS >= REQUIRED_BLINKS:
                                LIVENESS_PASSED = True
                        COUNTER = 0

            # --- ATTENTIVENESS LOGIC (Remains the same) ---
            face_region = frame[y:y+h, x:x+w]
            current_expression, expression_color = classify_expression_from_face(face_region)
            yaw_angle, pitch_angle = get_head_pose_from_bbox(recognized_face_bbox, frame.shape)
            
            if yaw_angle < YAW_THRESHOLD and pitch_angle < PITCH_THRESHOLD:
                is_attentive_this_frame = True

            # --- ATTENDANCE MARKING (Final Status) ---
            if best_match_name != "Unknown":
                if LIVENESS_PASSED:
                    # Mark attendance only once
                    if best_match_id not in present_students:
                        present_students.add(best_match_id)
                        print(f"Attendance Marked: {best_match_name} ({best_match_id})")
                        
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 3) # Green box
                    cv2.putText(frame, f"PRESENT ({best_match_id})", (left, top - 20), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 0), 1)
                else:
                    # Show Liveness Check Prompt AND current EAR value
                    cv2.putText(frame, f"BLINK {TOTAL_BLINKS}/{REQUIRED_BLINKS} ({current_ear:.2f})", 
                                (left, top - 20), cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 255, 255), 1)
        
        # --- Three-Strike Logic for Distraction (Simplified) ---
        # ... (Distraction logic remains the same) ...
        if is_attentive_this_frame:
            # ... (Attentive logic) ...
            pass
        else:
            # ... (Inattentive logic) ...
            pass

        # ... (Log data remains the same) ...

        # --- Visual Feedback ---
        # ... (Visual feedback remains the same) ...
        
        cv2.imshow(window_name, frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == ord('s'):
            break

    except Exception as e:
        print(f"Unexpected error: {e}")
        break

# --- Cleanup and Report Generation (Uses ID for accuracy) ---
print("Stopping monitor and generating report...")
cap.release()
cv2.destroyAllWindows()

# 1. Attendance Report
print("\n--- ATTENDANCE REPORT ---")
print(f"Total Enrolled Students: {len(known_face_ids)}")
if present_students:
    print("Present Students (Liveness Passed - ID):")
    # Display name along with ID
    present_names = [f"{known_face_names[known_face_ids.index(id)]} ({id})" for id in present_students if id in known_face_ids]
    for student in sorted(present_names):
        print(f"- {student}")
else:
    print("No students were recognized or Liveness check was not passed.")
print("-------------------------")

df = pd.DataFrame(attentiveness_log)
if not df.empty:
    report_filename_csv = f"monitor_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(report_filename_csv, index=False)
    print(f"✓ Saved report to: {report_filename_csv}")

else:
    print("No data logged. No report generated.")

print("✓ Process finished successfully!")