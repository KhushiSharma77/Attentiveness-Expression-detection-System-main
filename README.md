# Attendance & Expression System - Dashboard + Recognition + Enrollment

This workspace contains multiple scripts to track attentiveness, recognize students, enroll faces, and run a simple web dashboard.

Files added:
- `recognition.py` - DeepFace-based embeddings registry and recognition utilities.
- `dashboard.py` - Flask app streaming webcam and providing registry/detections API.
- `enroll_gui.py` - Simple enrollment utility to capture and register faces.
- `requirements.txt` - Python packages required.

Quick start (in your project directory, with the virtualenv activated):

Windows (cmd):

```bat
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe dashboard.py
```

Enroll a student (separate terminal):

```bat
.venv\Scripts\python.exe enroll_gui.py
```

Open dashboard in browser:

http://localhost:5000/

Notes:
- DeepFace embedding extraction can take time on first run.
- If `deepface` is not installed, the system falls back to a histogram-based encoding (less accurate).
- The registry is saved to `face_registry_embeddings.json`.

If you want, I can now:
- Integrate `dashboard.py` with the existing attendance trackers to show live attentiveness and expression stats.
- Replace histogram fallbacks with a local light-weight embedding model for faster performance.
