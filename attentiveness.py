import cv2
import pandas as pd
import datetime
import matplotlib.pyplot as plt
import numpy as np
import dlib
from scipy.spatial import distance as dist
from imutils import face_utils

# Import for emotion/face detection
from deepface import DeepFace

# --- Dlib Model Path (MUST BE DOWNLOADED) ---
SHAPE_PREDICTOR_PATH = "shape_predictor_68_face_landmarks.dat"

# --- Configuration and Initialization ---
# Tuning parameters
SECONDS_TO_DISTRACT = 10
WEBCAM_FPS = 30
STRIKE_BUFFER_SECONDS = 5
STRIKE_BUFFER_FRAMES = STRIKE_BUFFER_SECONDS * WEBCAM_FPS
DISTRACTION_THRESHOLD = SECONDS_TO_DISTRACT * WEBCAM_FPS

# Head Pose Thresholds (in degrees)
YAW_THRESHOLD = 20  # If head is turned left/right by more than 20 degrees
PITCH_THRESHOLD = 15  # If head is tilted up/down by more than 15 degrees

# Geometric Expression Thresholds (kept for debug only)
MAR_SMILE_THRESHOLD = 0.30
EBH_CONFUSED_THRESHOLD = 0.50

# How often (frames) to run the heavy DeepFace analyze (throttle)
DEEPFACE_THROTTLE_FRAMES = 3

# Colors for expressions (used in visualization)
expression_colors = {
    "Neutral": (255, 255, 255),
    "Happy": (0, 255, 0),
    "Sad": (255, 0, 0),
    "Angry": (0, 0, 255),
    "Surprise": (255, 255, 0),
    "Fear": (0, 255, 255),
    "Disgust": (255, 0, 255),
    "Unknown": (200, 200, 200),
    "Confusion": (255, 128, 0),
    "Smiling": (0, 255, 255)
}

# --- Dlib Setup ---
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(SHAPE_PREDICTOR_PATH)

# --- Geometry Functions ---
def euclidean_distance(pA, pB):
    return dist.euclidean(pA, pB)

def mouth_aspect_ratio(mouth):
    # mouth is a (20,2) array (landmarks 48..67)
    A = euclidean_distance(mouth[1], mouth[7])  # 61-67
    B = euclidean_distance(mouth[2], mouth[6])  # 62-66
    C = euclidean_distance(mouth[3], mouth[5])  # 63-65
    L = euclidean_distance(mouth[0], mouth[6])  # 48-54
    if L == 0:
        return 0.0
    return (A + B + C) / (3.0 * L)

def eyebrow_height(shape):
    # shape is full 68 landmarks (0-based)
    right_eyebrow_mid = (shape[18] + shape[20]) / 2.0
    right_eye_top_mid = (shape[36] + shape[37]) / 2.0
    left_eyebrow_mid = (shape[23] + shape[25]) / 2.0
    left_eye_top_mid = (shape[42] + shape[43]) / 2.0
    d_right = euclidean_distance(right_eyebrow_mid, right_eye_top_mid)
    d_left = euclidean_distance(left_eyebrow_mid, left_eye_top_mid)
    eye_width = euclidean_distance(shape[36], shape[45])
    if eye_width == 0:
        return 0.0
    return ((d_right + d_left) / 2.0) / eye_width

# Keep the old classify_expression for geometric fallback (not used for final decision)
def classify_expression_geo(shape):
    mouth = shape[48:68]
    mar = mouth_aspect_ratio(mouth)
    ebh = eyebrow_height(shape)
    if mar > MAR_SMILE_THRESHOLD:
        return "SMILING", (0, 255, 255), mar, ebh
    if ebh > EBH_CONFUSED_THRESHOLD:
        return "CONFUSION", (255, 128, 0), mar, ebh
    return "NEUTRAL", (255, 255, 255), mar, ebh

# Head Pose Estimation setup (3D model points)
def get_head_pose_angles(shape, frame_size):
    try:
        image_points = np.array([
            shape[30],  # Nose tip
            shape[8],   # Chin
            shape[36],  # Left eye left corner
            shape[45],  # Right eye right corner
            shape[48],  # Left mouth corner
            shape[54]   # Right mouth corner
        ], dtype="double")

        model_points = np.array([
            (0.0, 0.0, 0.0),
            (0.0, -330.0, -65.0),
            (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0),
            (-150.0, -150.0, -125.0),
            (150.0, -150.0, -125.0)
        ])

        (height, width) = frame_size[:2]
        focal_length = width
        center = (width / 2, height / 2)
        camera_matrix = np.array(
            [[focal_length, 0, center[0]],
             [0, focal_length, center[1]],
             [0, 0, 1]], dtype="double")

        dist_coeffs = np.zeros(4)
        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE)

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        R = rotation_matrix
        yaw = np.arctan2(R[1, 0], R[0, 0])
        pitch = np.arctan2(-R[2, 0], np.sqrt(R[2, 1] ** 2 + R[2, 2] ** 2))
        yaw_deg = np.degrees(yaw)
        pitch_deg = np.degrees(pitch)
        return abs(yaw_deg), abs(pitch_deg)
    except Exception:
        # On any failure, return zeros (assume forward-looking)
        return 0.0, 0.0

# --- Initialization Continued ---
try:
    with open(SHAPE_PREDICTOR_PATH, 'rb'):
        pass
except IOError:
    print("\n--- ERROR ---")
    print(f"Dlib shape predictor file not found at: {SHAPE_PREDICTOR_PATH}")
    print("Please download it and place it in the same directory.")
    print("--- ERROR ---")
    exit()

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

window_name = 'Attentiveness & Expression Monitor'
cv2.namedWindow(window_name, cv2.WND_PROP_FULLSCREEN)
cv2.setWindowProperty(window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

attentive_frames = 0
total_frames = 0
attentiveness_log = []
distraction_frames_counter = 0
status = "ATTENTIVE"
status_color = (0, 255, 0)
current_expression = "NEUTRAL"
current_mar = 0.0
current_ebh = 0.0

distraction_event_counter = 0
is_currently_inattentive = False
inattentive_frame_buffer_counter = 0

frame_counter = 0  # used to throttle DeepFace

print(f"Starting monitoring with a {STRIKE_BUFFER_SECONDS}-second strike buffer... Press 'q' to quit.")

while True:
    try:
        ret, frame = cap.read()
        if not ret:
            break

        total_frames += 1
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects = detector(gray, 0)
        is_attentive_this_frame = False

        # Defaults for yaw/pitch so visualization doesn't crash when no face
        yaw_angle, pitch_angle = 0.0, 0.0
        expression_color = expression_colors.get("Unknown", (200, 200, 200))

        if len(rects) > 0:
            rect = rects[0]
            (x, y, w, h) = face_utils.rect_to_bb(rect)
            cv2.rectangle(frame, (x, y), (x + w, y + h), status_color, 2)

            shape = predictor(gray, rect)
            shape = face_utils.shape_to_np(shape)

            # Geometric metrics for debug
            geo_expression, geo_color, current_mar, current_ebh = classify_expression_geo(shape)

            # Head pose
            yaw_angle, pitch_angle = get_head_pose_angles(shape, frame.shape)
            if yaw_angle < YAW_THRESHOLD and pitch_angle < PITCH_THRESHOLD:
                is_attentive_this_frame = True

            # Draw landmarks (highlight key points)
            for (i, (px, py)) in enumerate(shape):
                if i in [30, 8, 36, 45, 48, 54]:
                    cv2.circle(frame, (px, py), 2, (255, 0, 0), -1)
                elif i in [48, 54, 52, 59]:
                    cv2.circle(frame, (px, py), 2, geo_color, -1)

            # --- Expression detection with DeepFace (throttled) ---
            frame_counter += 1
            if frame_counter >= DEEPFACE_THROTTLE_FRAMES:
                frame_counter = 0
                try:
                    # analyze only the face region to speed up slightly
                    face_img = frame[y:y + h, x:x + w]
                    # DeepFace returns dict or list depending on version; handle both
                    df_result = DeepFace.analyze(face_img, actions=['emotion'], enforce_detection=False)
                    if isinstance(df_result, list) and len(df_result) > 0:
                        df_result = df_result[0]
                    dominant = df_result.get('dominant_emotion', None)
                    if dominant is None and 'emotion' in df_result:
                        # some versions store emotions differently
                        dominant = max(df_result['emotion'], key=df_result['emotion'].get)
                    if dominant is None:
                        current_expression = "Unknown"
                    else:
                        # Normalize common labels
                        dominant = dominant.strip().lower()
                        if dominant == "happy":
                            current_expression = "Happy"
                        elif dominant in ("surprise", "surprised"):
                            current_expression = "Surprise"
                        elif dominant == "neutral":
                            current_expression = "Neutral"
                        elif dominant == "sad":
                            current_expression = "Sad"
                        elif dominant == "angry":
                            current_expression = "Angry"
                        elif dominant == "fear":
                            current_expression = "Fear"
                        elif dominant == "disgust":
                            current_expression = "Disgust"
                        else:
                            current_expression = dominant.title()
                except Exception as ex:
                    # Keep previous expression on failure
                    # print("DeepFace error (ignored):", ex)
                    pass

            # Choose color for visualization
            expression_color = expression_colors.get(current_expression, (255, 255, 255))

        # --- Flicker-Resistant Three Strikes Logic ---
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
                if distraction_event_counter >= 3:
                    distraction_frames_counter += 1
                    if distraction_frames_counter > DISTRACTION_THRESHOLD:
                        status = "DISTRACTED"
                        status_color = (0, 0, 255)
            else:
                status = "BUFFERING"
                status_color = (0, 255, 255)

        attentiveness_log.append({'timestamp': datetime.datetime.now(), 'status': status, 'expression': current_expression})

        # --- Visual Feedback ---
        cv2.putText(frame, f"Status: {status}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, status_color, 3)
        cv2.putText(frame, f"Expression: {current_expression}", (20, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, expression_color, 2)
        cv2.putText(frame, f"Yaw: {yaw_angle:.1f} | Pitch: {pitch_angle:.1f}", (20, 200),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)

        cv2.putText(frame, f"MAR: {current_mar:.2f} (Smile)", (frame.shape[1] - 300, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"EBH: {current_ebh:.2f} (Confusion)", (frame.shape[1] - 300, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if total_frames > 0:
            attentiveness_percentage = (attentive_frames / total_frames) * 100
        else:
            attentiveness_percentage = 100.0
        cv2.putText(frame, f"Attentiveness: {attentiveness_percentage:.2f}%", (20, frame.shape[0] - 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        strike_text = f"Distraction Strikes: {distraction_event_counter}"
        cv2.putText(frame, strike_text, (20, frame.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    except cv2.error as e:
        print(f"OpenCV Runtime Error (ignoring this frame): {e}")
        continue
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        break

# --- Cleanup and Report Generation ---
print("Stopping monitor and generating report...")
cap.release()
cv2.destroyAllWindows()

df = pd.DataFrame(attentiveness_log)
if not df.empty:
    report_filename_csv = f"interview_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    df.to_csv(report_filename_csv, index=False)
    print(f"Successfully saved report to {report_filename_csv}")

    final_statuses = df[df['status'].isin(['ATTENTIVE', 'DISTRACTED'])]
    status_counts = final_statuses['status'].value_counts()

    plt.figure(figsize=(8, 8))
    color_map = {'ATTENTIVE': 'green', 'DISTRACTED': 'red', 'BUFFERING': 'yellow'}
    pie_colors = [color_map.get(label, 'gray') for label in status_counts.index]
    plt.pie(status_counts, labels=status_counts.index, autopct='%1.1f%%', startangle=140, colors=pie_colors)
    plt.title('Attentiveness Summary')
    plt.ylabel('')
    report_filename_png = f"attentiveness_summary_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(report_filename_png)

    expression_counts = df['expression'].value_counts()
    plt.figure(figsize=(8, 6))
    # avoid color mismatch if labels vary: use repeating palette
    colors = ['blue', 'orange', 'green', 'red', 'purple', 'brown']
    expression_counts.plot(kind='bar', color=[colors[i % len(colors)] for i in range(len(expression_counts))])
    plt.title('Expression Count Summary')
    plt.ylabel('Frames Count')
    plt.xlabel('Expression')
    plt.xticks(rotation=0)
    report_filename_expr_png = f"expression_summary_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    plt.savefig(report_filename_expr_png)
    print(f"Successfully saved expression chart to {report_filename_expr_png}")
    plt.show()
else:
    print("No data logged. Report and charts were not generated.")

print("Process finished.")
