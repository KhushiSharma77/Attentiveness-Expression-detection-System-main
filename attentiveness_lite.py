import cv2
import pandas as pd
import datetime
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import distance as dist
import warnings
import threading
warnings.filterwarnings('ignore')

# Import DeepFace for emotion detection (in background thread)
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False
    print("DeepFace not available - using fallback expression detection")

# --- Configuration and Initialization ---
SECONDS_TO_DISTRACT = 10
WEBCAM_FPS = 30
STRIKE_BUFFER_SECONDS = 5
STRIKE_BUFFER_FRAMES = STRIKE_BUFFER_SECONDS * WEBCAM_FPS
DISTRACTION_THRESHOLD = SECONDS_TO_DISTRACT * WEBCAM_FPS

# Head Pose Thresholds (in degrees)
YAW_THRESHOLD = 20
PITCH_THRESHOLD = 15

# Expression classification thresholds
MAR_SMILE_THRESHOLD = 0.30
EBH_CONFUSED_THRESHOLD = 0.50

# Colors for status visualization
expression_colors = {
    "Neutral": (255, 255, 255),
    "Happy": (0, 255, 0),
    "Sad": (255, 0, 0),
    "Angry": (0, 0, 255),
    "Surprise": (255, 255, 0),
    "Fear": (0, 255, 255),
    "Disgust": (255, 0, 255),
    "Unknown": (200, 200, 200),
}

# --- Face Detection Setup (OpenCV Haar Cascade - no dlib or TensorFlow needed) ---
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)
eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

if face_cascade.empty():
    print("Error: Could not load face cascade classifier")
    exit()

# --- Geometry Functions ---
def euclidean_distance(pA, pB):
    return dist.euclidean(pA, pB)

def mouth_aspect_ratio(mouth_points):
    """Estimate MAR from mouth region (simplified)"""
    if len(mouth_points) < 2:
        return 0.0
    # Simple: top-bottom distance / left-right distance
    top = min(p[1] for p in mouth_points)
    bottom = max(p[1] for p in mouth_points)
    left = min(p[0] for p in mouth_points)
    right = max(p[0] for p in mouth_points)
    
    height = bottom - top
    width = right - left
    if width == 0:
        return 0.0
    return height / width

def get_head_pose_from_bbox(face_bbox, frame_shape):
    """
    Estimate head pose from face bounding box position.
    Simplified approach: assumes face center deviation = head pose
    """
    x, y, w, h = face_bbox
    frame_h, frame_w = frame_shape[:2]
    
    # Face center
    face_center_x = x + w / 2.0
    face_center_y = y + h / 2.0
    frame_center_x = frame_w / 2.0
    frame_center_y = frame_h / 2.0
    
    # Yaw: horizontal deviation (pseudo-degrees, scaled)
    yaw_angle = abs(face_center_x - frame_center_x) / (frame_w / 2.0) * 25.0
    
    # Pitch: vertical deviation (pseudo-degrees, scaled)
    pitch_angle = abs(face_center_y - frame_center_y) / (frame_h / 2.0) * 20.0
    
    return yaw_angle, pitch_angle

def classify_expression_deepface_sync(face_region):
    """Detect emotion using DeepFace (blocking)"""
    if not DEEPFACE_AVAILABLE or face_region is None or face_region.size == 0:
        return "Neutral", (255, 255, 255)
    
    try:
        result = DeepFace.analyze(face_region, actions=['emotion'], enforce_detection=False, silent=True)
        if isinstance(result, list):
            result = result[0]
        
        emotion = result.get('dominant_emotion', 'neutral').lower()
        
        # Map emotions to colors
        emotion_colors = {
            'happy': (0, 255, 0),
            'sad': (255, 0, 0),
            'angry': (0, 0, 255),
            'surprise': (255, 255, 0),
            'fear': (0, 255, 255),
            'disgust': (255, 0, 255),
            'neutral': (255, 255, 255),
        }
        
        color = emotion_colors.get(emotion, (200, 200, 200))
        label = emotion.capitalize()
        return label, color
    except Exception as e:
        return "Neutral", (255, 255, 255)

def classify_expression_from_face(face_region):
    """
    Expression classification - uses DeepFace if available, fallback to simple HSV method
    """
    if DEEPFACE_AVAILABLE:
        return classify_expression_deepface_sync(face_region)
    else:
        # Fallback to simple HSV-based method
        if face_region is None or face_region.size == 0:
            return "Neutral", (255, 255, 255)
        
        hsv = cv2.cvtColor(face_region, cv2.COLOR_BGR2HSV)
        v_mean = hsv[:,:,2].mean()
        s_mean = hsv[:,:,1].mean()
        
        if v_mean > 150:
            return "Happy", (0, 255, 0)
        elif s_mean < 50:
            return "Neutral", (255, 255, 255)
        else:
            return "Neutral", (255, 255, 255)

# --- Main Program ---
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

# Set webcam resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

window_name = 'Attentiveness & Expression Monitor (Lite)'
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

attentive_frames = 0
total_frames = 0
attentiveness_log = []
distraction_frames_counter = 0
status = "ATTENTIVE"
status_color = (0, 255, 0)
current_expression = "NEUTRAL"
current_mar = 0.0

distraction_event_counter = 0
is_currently_inattentive = False
inattentive_frame_buffer_counter = 0

print(f"Starting Attentiveness Monitor (Lite) with a {STRIKE_BUFFER_SECONDS}-second strike buffer...")
print("Press 'q' to quit, 's' to save report and exit.")

while True:
    try:
        ret, frame = cap.read()
        if not ret:
            break

        total_frames += 1
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces using Haar Cascade
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        
        is_attentive_this_frame = False
        yaw_angle, pitch_angle = 0.0, 0.0
        expression_color = expression_colors.get("Unknown", (200, 200, 200))

        if len(faces) > 0:
            # Use the largest face
            (x, y, w, h) = faces[0]
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), status_color, 2)
            
            # Extract face region for expression analysis
            face_region = frame[y:y+h, x:x+w]
            
            # Classify expression
            current_expression, expression_color = classify_expression_from_face(face_region)
            
            # Head pose estimation from bbox
            yaw_angle, pitch_angle = get_head_pose_from_bbox((x, y, w, h), frame.shape)
            
            # Determine attentiveness: face detected and head pose OK
            if yaw_angle < YAW_THRESHOLD and pitch_angle < PITCH_THRESHOLD:
                is_attentive_this_frame = True
            
            # Draw face region corners
            cv2.circle(frame, (x, y), 3, (255, 0, 0), -1)
            cv2.circle(frame, (x + w, y), 3, (255, 0, 0), -1)
            cv2.circle(frame, (x, y + h), 3, (255, 0, 0), -1)
            cv2.circle(frame, (x + w, y + h), 3, (255, 0, 0), -1)
            
            # Detect eyes within face region
            eyes = eye_cascade.detectMultiScale(gray[y:y+h, x:x+w], scaleFactor=1.05, minNeighbors=3, minSize=(15, 15))
            if len(eyes) < 2:
                # If eyes not detected clearly, reduce attentiveness confidence
                is_attentive_this_frame = False

        # --- Three-Strike Logic for Distraction ---
        if is_attentive_this_frame:
            inattentive_frame_buffer_counter = 0
            distraction_frames_counter = 0
            if is_currently_inattentive:
                is_currently_inattentive = False
            status = "ATTENTIVE"
            status_color = (0, 255, 0)
            attentive_frames += 1
        else:
            inattentive_frame_buffer_counter += 1
            if inattentive_frame_buffer_counter > STRIKE_BUFFER_FRAMES:
                if not is_currently_inattentive:
                    is_currently_inattentive = True
                    distraction_event_counter += 1
                    print(f"[Strike {distraction_event_counter}] Inattentiveness detected")
                
                if distraction_event_counter >= 3:
                    distraction_frames_counter += 1
                    if distraction_frames_counter > DISTRACTION_THRESHOLD:
                        status = "DISTRACTED"
                        status_color = (0, 0, 255)
            else:
                status = "BUFFERING"
                status_color = (0, 255, 255)

        attentiveness_log.append({
            'timestamp': datetime.datetime.now(),
            'status': status,
            'expression': current_expression,
            'yaw': yaw_angle,
            'pitch': pitch_angle
        })

        # --- Visual Feedback ---
        # Status
        cv2.putText(frame, f"Status: {status}", (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, status_color, 3)
        
        # Expression
        cv2.putText(frame, f"Expression: {current_expression}", (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, expression_color, 2)
        
        # Head Pose
        cv2.putText(frame, f"Yaw: {yaw_angle:.1f}° | Pitch: {pitch_angle:.1f}°", (20, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
        
        # Attentiveness percentage
        if total_frames > 0:
            attentiveness_percentage = (attentive_frames / total_frames) * 100
        else:
            attentiveness_percentage = 100.0
        cv2.putText(frame, f"Attentiveness: {attentiveness_percentage:.2f}%",
                    (20, frame.shape[0] - 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        # Distraction strikes
        cv2.putText(frame, f"Distraction Strikes: {distraction_event_counter}",
                    (20, frame.shape[0] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
        
        # Instructions
        cv2.putText(frame, "Press 'q' to quit | 's' to save & exit",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
        
        cv2.imshow(window_name, frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Quit requested by user.")
            break
        elif key == ord('s'):
            print("Saving report and exiting...")
            break

    except cv2.error as e:
        print(f"OpenCV error (skipping frame): {e}")
        continue
    except Exception as e:
        print(f"Unexpected error: {e}")
        break

# --- Cleanup and Report Generation ---
print("Stopping monitor and generating report...")
cap.release()
cv2.destroyAllWindows()

df = pd.DataFrame(attentiveness_log)
if not df.empty:
    # Save CSV report
    report_filename_csv = f"interview_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(report_filename_csv, index=False)
    print(f"✓ Saved report to: {report_filename_csv}")

    # Generate pie chart for status distribution
    final_statuses = df[df['status'].isin(['ATTENTIVE', 'DISTRACTED'])]
    if not final_statuses.empty:
        status_counts = final_statuses['status'].value_counts()
        
        plt.figure(figsize=(8, 8))
        color_map = {'ATTENTIVE': 'green', 'DISTRACTED': 'red', 'BUFFERING': 'yellow'}
        pie_colors = [color_map.get(label, 'gray') for label in status_counts.index]
        plt.pie(status_counts, labels=status_counts.index, autopct='%1.1f%%',
                startangle=140, colors=pie_colors)
        plt.title('Attentiveness Summary')
        plt.ylabel('')
        
        report_filename_png = f"attentiveness_summary_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(report_filename_png)
        print(f"✓ Saved attentiveness chart to: {report_filename_png}")

    # Generate expression count chart
    expression_counts = df['expression'].value_counts()
    if not expression_counts.empty:
        plt.figure(figsize=(10, 6))
        colors = ['blue', 'orange', 'green', 'red', 'purple', 'brown', 'pink', 'gray']
        expression_counts.plot(kind='bar',
                              color=[colors[i % len(colors)] for i in range(len(expression_counts))])
        plt.title('Expression Count Summary')
        plt.ylabel('Frame Count')
        plt.xlabel('Expression')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        report_filename_expr = f"expression_summary_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        plt.savefig(report_filename_expr)
        print(f"✓ Saved expression chart to: {report_filename_expr}")
    
    plt.show()
else:
    print("No data logged. No report generated.")

print("✓ Process finished successfully!")
