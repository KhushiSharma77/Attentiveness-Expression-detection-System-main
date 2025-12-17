from flask import Flask, render_template, jsonify
from flask_socketio import SocketIO, emit
import threading
import time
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
import pickle
import os

# --- DeepFace Import (Optional for Expression) ---
try:
    from deepface import DeepFace
    DEEPFACE_AVAILABLE = True
except ImportError:
    DEEPFACE_AVAILABLE = False
    print("WARNING: DeepFace not available - using fallback expression detection (Neutral)")

warnings.filterwarnings('ignore')

# --- Flask & SocketIO Initialization ---
app = Flask(__name__)
app.config['SECRET_KEY'] = 'attendance_system_secret_key_2024'
socketio = SocketIO(app, cors_allowed_origins="*")

# --- Global State Variables ---
monitoring_active = False  # Controls the monitoring loop
detection_thread = None    # Thread for running the CV loop

# --- Attendance and Monitoring Data ---
present_students_ids = set()
current_detections = []  # List to hold latest frame detections for the dashboard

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

# --- ENROLLMENT (DYNAMIC LOADING) ---
ENCODING_FILE = 'face_encodings.pkl'
known_face_encodings = []
known_face_names = []
known_face_ids = []  # New list for Enrollment ID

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

# --- Geometry and Expression Functions ---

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
    if not DEEPFACE_AVAILABLE:
        return "Neutral", (255, 255, 255)

    try:
        df_result = DeepFace.analyze(face_region, actions=['emotion'], enforce_detection=False)
        if isinstance(df_result, list) and len(df_result) > 0:
            df_result = df_result[0]
        dominant = df_result.get('dominant_emotion', None)
        if dominant is None and 'emotion' in df_result:
            dominant = max(df_result['emotion'], key=df_result['emotion'].get)
        if dominant is None:
            return "Unknown", expression_colors.get("Unknown", (200, 200, 200))

        dominant = dominant.strip().lower()
        if dominant == "happy":
            return "Happy", expression_colors.get("Happy", (0, 255, 0))
        elif dominant in ("surprise", "surprised"):
            return "Surprise", expression_colors.get("Surprise", (255, 255, 0))
        elif dominant == "neutral":
            return "Neutral", expression_colors.get("Neutral", (255, 255, 255))
        elif dominant == "sad":
            return "Sad", expression_colors.get("Sad", (255, 0, 0))
        elif dominant == "angry":
            return "Angry", expression_colors.get("Angry", (0, 0, 255))
        elif dominant == "fear":
            return "Fear", expression_colors.get("Fear", (0, 255, 255))
        elif dominant == "disgust":
            return "Disgust", expression_colors.get("Disgust", (255, 0, 255))
        else:
            return dominant.title(), expression_colors.get("Unknown", (200, 200, 200))
    except Exception:
        return "Neutral", expression_colors.get("Neutral", (255, 255, 255))

def classify_expression_from_face(face_region):
    return classify_expression_deepface_sync(face_region)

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

class AttendanceSystem:
    def __init__(self):
        self.cap = None
        self.monitoring_active = False
        self.known_face_encodings = []
        self.known_face_names = []
        self.known_face_ids = []
        self.present_students = set()
        self.attendance_log = []

        # Attentiveness monitoring variables
        self.attentive_frames = 0
        self.total_frames = 0
        self.attentiveness_log = []
        self.distraction_frames_counter = 0
        self.status = "ATTENTIVE"
        self.status_color = (0, 255, 0)
        self.current_expression = "NEUTRAL"
        self.current_mar = 0.0
        self.current_ebh = 0.0
        self.distraction_event_counter = 0
        self.is_currently_inattentive = False
        self.inattentive_frame_buffer_counter = 0
        self.frame_counter = 0  # used to throttle DeepFace

        self.load_enrolled_students()

    def load_enrolled_students(self):
        """Load enrolled students from pickle file"""
        ENCODING_FILE = 'face_encodings.pkl'
        if os.path.exists(ENCODING_FILE):
            with open(ENCODING_FILE, 'rb') as f:
                enrolled_data = pickle.load(f)

            for data in enrolled_data:
                self.known_face_encodings.append(data['encoding'])
                self.known_face_names.append(data['name'])
                self.known_face_ids.append(data['id'])

            print(f"Loaded {len(enrolled_data)} students")
        else:
            print("No enrolled students found")

    def start_monitoring(self):
        """Start attendance monitoring"""
        if self.cap is None:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                return False

        self.monitoring_active = True
        self.present_students = set()
        self.attendance_log = []

        # Reset attentiveness monitoring variables
        self.attentive_frames = 0
        self.total_frames = 0
        self.attentiveness_log = []
        self.distraction_frames_counter = 0
        self.status = "ATTENTIVE"
        self.status_color = (0, 255, 0)
        self.current_expression = "NEUTRAL"
        self.current_mar = 0.0
        self.current_ebh = 0.0
        self.distraction_event_counter = 0
        self.is_currently_inattentive = False
        self.inattentive_frame_buffer_counter = 0
        self.frame_counter = 0

        # Start monitoring thread
        thread = threading.Thread(target=self.monitor_loop)
        thread.daemon = True
        thread.start()
        return True

    def stop_monitoring(self):
        """Stop attendance monitoring"""
        self.monitoring_active = False
        if self.cap:
            self.cap.release()
            self.cap = None

    def monitor_loop(self):
        """Main monitoring loop with attentiveness detection"""
        FACE_DISTANCE_THRESHOLD = 0.6

        while self.monitoring_active:
            try:
                ret, frame = self.cap.read()
                if not ret:
                    break

                self.total_frames += 1
                frame = cv2.flip(frame, 1)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                rects = detector(gray, 0)
                is_attentive_this_frame = False

                # Defaults for yaw/pitch so visualization doesn't crash when no face
                yaw_angle, pitch_angle = 0.0, 0.0
                expression_color = expression_colors.get("Unknown", (200, 200, 200))

                # Process frame for face recognition
                small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
                rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

                face_locations = face_recognition.face_locations(rgb_small_frame)
                face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

                current_detections = []

                for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
                    # Scale back coordinates
                    top *= 4; right *= 4; bottom *= 4; left *= 4

                    # Match face
                    if self.known_face_encodings:
                        face_distances = face_recognition.face_distance(self.known_face_encodings, face_encoding)
                        best_match_index = np.argmin(face_distances)

                        if face_distances[best_match_index] < FACE_DISTANCE_THRESHOLD:
                            name = self.known_face_names[best_match_index]
                            student_id = self.known_face_ids[best_match_index]

                            # Mark attendance if not already marked
                            if student_id not in self.present_students:
                                self.present_students.add(student_id)
                                timestamp = datetime.datetime.now().strftime('%H:%M:%S')
                                self.attendance_log.append({
                                    'name': name,
                                    'id': student_id,
                                    'timestamp': timestamp,
                                    'status': 'Present'
                                })

                            current_detections.append({
                                'name': name,
                                'id': student_id,
                                'bbox': [left, top, right, bottom],
                                'status': 'present'
                            })
                        else:
                            current_detections.append({
                                'name': 'Unknown',
                                'id': 'Unknown',
                                'bbox': [left, top, right, bottom],
                                'status': 'unknown'
                            })

                # Attentiveness detection logic
                if len(rects) > 0:
                    rect = rects[0]
                    (x, y, w, h) = face_utils.rect_to_bb(rect)

                    shape = predictor(gray, rect)
                    shape = face_utils.shape_to_np(shape)

                    # Geometric metrics for debug
                    geo_expression, geo_color, self.current_mar, self.current_ebh = classify_expression_geo(shape)

                    # Head pose
                    yaw_angle, pitch_angle = get_head_pose_angles(shape, frame.shape)
                    if yaw_angle < YAW_THRESHOLD and pitch_angle < PITCH_THRESHOLD:
                        is_attentive_this_frame = True

                    # --- Expression detection with DeepFace (throttled) ---
                    self.frame_counter += 1
                    if self.frame_counter >= DEEPFACE_THROTTLE_FRAMES:
                        self.frame_counter = 0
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
                                self.current_expression = "Unknown"
                            else:
                                # Normalize common labels
                                dominant = dominant.strip().lower()
                                if dominant == "happy":
                                    self.current_expression = "Happy"
                                elif dominant in ("surprise", "surprised"):
                                    self.current_expression = "Surprise"
                                elif dominant == "neutral":
                                    self.current_expression = "Neutral"
                                elif dominant == "sad":
                                    self.current_expression = "Sad"
                                elif dominant == "angry":
                                    self.current_expression = "Angry"
                                elif dominant == "fear":
                                    self.current_expression = "Fear"
                                elif dominant == "disgust":
                                    self.current_expression = "Disgust"
                                else:
                                    self.current_expression = dominant.title()
                        except Exception as ex:
                            # Keep previous expression on failure
                            pass

                    # Choose color for visualization
                    expression_color = expression_colors.get(self.current_expression, (255, 255, 255))

                # --- Flicker-Resistant Three Strikes Logic ---
                if is_attentive_this_frame:
                    self.inattentive_frame_buffer_counter = 0
                    self.distraction_frames_counter = 0
                    if self.is_currently_inattentive:
                        self.is_currently_inattentive = False
                    self.status = "ATTENTIVE"
                    self.status_color = (0, 255, 0)
                    self.attentive_frames += 1
                else:
                    self.inattentive_frame_buffer_counter += 1
                    if self.inattentive_frame_buffer_counter > STRIKE_BUFFER_FRAMES:
                        if not self.is_currently_inattentive:
                            self.is_currently_inattentive = True
                            self.distraction_event_counter += 1
                        if self.distraction_event_counter >= 3:
                            self.distraction_frames_counter += 1
                            if self.distraction_frames_counter > DISTRACTION_THRESHOLD:
                                self.status = "DISTRACTED"
                                self.status_color = (0, 0, 255)
                    else:
                        self.status = "BUFFERING"
                        self.status_color = (0, 255, 255)

                self.attentiveness_log.append({
                    'timestamp': datetime.datetime.now(),
                    'status': self.status,
                    'expression': self.current_expression
                })

                # Emit current detections to frontend with attentiveness data
                socketio.emit('attendance_update', {
                    'detections': current_detections,
                    'present_count': len(self.present_students),
                    'total_enrolled': len(self.known_face_ids),
                    'attentiveness_status': self.status,
                    'current_expression': self.current_expression,
                    'yaw_angle': yaw_angle,
                    'pitch_angle': pitch_angle,
                    'present_students': [{'name': self.known_face_names[i], 'id': self.known_face_ids[i], 'timestamp': next((log['timestamp'] for log in self.attendance_log if log['id'] == self.known_face_ids[i]), 'N/A')} for i in range(len(self.known_face_ids)) if self.known_face_ids[i] in self.present_students],
                    'absent_students': [{'name': self.known_face_names[i], 'id': self.known_face_ids[i]} for i in range(len(self.known_face_ids)) if self.known_face_ids[i] not in self.present_students]
                })

                time.sleep(0.1)  # Small delay to prevent overwhelming

            except Exception as e:
                print(f"Monitoring error: {e}")
                break

        self.monitoring_active = False

    def get_attendance_report(self):
        """Get attendance report with present and absent students"""
        present_list = []
        absent_list = []

        for i, student_id in enumerate(self.known_face_ids):
            student_name = self.known_face_names[i]
            if student_id in self.present_students:
                # Find timestamp for this student
                timestamp = "N/A"
                for log in self.attendance_log:
                    if log['id'] == student_id:
                        timestamp = log['timestamp']
                        break
                present_list.append({
                    'name': student_name,
                    'id': student_id,
                    'timestamp': timestamp
                })
            else:
                absent_list.append({
                    'name': student_name,
                    'id': student_id
                })

        return {
            'present': present_list,
            'absent': absent_list,
            'total_enrolled': len(self.known_face_ids),
            'total_present': len(present_list),
            'total_absent': len(absent_list)
        }

    def get_attentiveness_report(self):
        """Get attentiveness monitoring report"""
        if self.total_frames > 0:
            attentiveness_percentage = (self.attentive_frames / self.total_frames) * 100
        else:
            attentiveness_percentage = 100.0

        return {
            'total_frames': self.total_frames,
            'attentive_frames': self.attentive_frames,
            'attentiveness_percentage': attentiveness_percentage,
            'current_status': self.status,
            'current_expression': self.current_expression,
            'distraction_events': self.distraction_event_counter,
            'yaw_angle': getattr(self, 'yaw_angle', 0.0),
            'pitch_angle': getattr(self, 'pitch_angle', 0.0),
            'mar': self.current_mar,
            'ebh': self.current_ebh
        }

# Initialize attendance system
attendance_system = AttendanceSystem()

@app.route('/')
def index():
    if 'username' not in session:
        return redirect(url_for('login'))
    return redirect(url_for('dashboard'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        if username in users and check_password_hash(users[username], password):
            session['username'] = username
            return redirect(url_for('dashboard'))
        else:
            return render_template('login.html', error='Invalid credentials')

    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    attendance_system.stop_monitoring()
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    if 'username' not in session:
        return redirect(url_for('login'))

    report = attendance_system.get_attendance_report()
    return render_template('dashboard.html',
                         username=session['username'],
                         report=report,
                         monitoring=attendance_system.monitoring_active)

@app.route('/start_monitoring')
def start_monitoring():
    if 'username' not in session:
        return jsonify({'success': False, 'message': 'Not logged in'})

    if attendance_system.start_monitoring():
        return jsonify({'success': True, 'message': 'Monitoring started'})
    else:
        return jsonify({'success': False, 'message': 'Failed to start monitoring'})

@app.route('/stop_monitoring')
def stop_monitoring():
    if 'username' not in session:
        return jsonify({'success': False, 'message': 'Not logged in'})

    attendance_system.stop_monitoring()
    return jsonify({'success': True, 'message': 'Monitoring stopped'})

@app.route('/get_report')
def get_report():
    if 'username' not in session:
        return jsonify({'success': False, 'message': 'Not logged in'})

    report = attendance_system.get_attendance_report()
    attentiveness_report = attendance_system.get_attentiveness_report()
    return jsonify({'success': True, 'report': report, 'attentiveness': attentiveness_report})

@socketio.on('connect')
def handle_connect():
    print('Client connected')

@socketio.on('disconnect')
def handle_disconnect():
    print('Client disconnected')

if __name__ == '__main__':
    socketio.run(app, debug=True, host='0.0.0.0', port=8000)

