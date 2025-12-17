# 🎓 Attendance System - Web Dashboard

A modern web-based attendance monitoring system with face recognition, real-time tracking, and comprehensive reporting.

## ✨ Features

- **🔐 Secure Login System** - User authentication with session management
- **📹 Real-time Face Recognition** - Live webcam monitoring with face detection
- **📊 Interactive Dashboard** - Modern UI with live statistics and reports
- **👥 Student Management** - Dynamic loading of enrolled students
- **📈 Attendance Reports** - Shows both present and absent students
- **🔴 Live Monitoring** - Real-time detection updates via WebSocket
- **📱 Responsive Design** - Works on desktop and mobile devices

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Webcam connected
- Students enrolled via `enrollment_maker.py`

### Installation & Setup

1. **Install dependencies:**
   ```bash
   .venv\Scripts\pip.exe install -r requirements.txt
   ```

2. **Run the web application:**
   ```bash
   # Option 1: Direct Python
   .venv\Scripts\python.exe app.py

   # Option 2: Batch file
   run_web_app.bat
   ```

3. **Open in browser:**
   ```
   http://localhost:8000
   ```

### Default Login Credentials

| Username | Password  | Role      |
|----------|-----------|-----------|
| admin    | admin123  | Administrator |
| teacher  | teacher123| Teacher    |

## 📋 How to Use

### 1. Login
- Open `http://localhost:8000`
- Enter username and password
- Click "Sign In"

### 2. Dashboard Overview
- **Statistics Cards**: Total enrolled, present, absent, and attendance rate
- **Live Detections**: Real-time face detection feed
- **Present Students**: List with timestamps
- **Absent Students**: Missing students list

### 3. Start Monitoring
- Click "Start Monitoring" button
- Webcam will activate automatically
- System detects faces in real-time
- Attendance marked when students are recognized

### 4. View Reports
- **Present Students**: Shows who attended with timestamps
- **Absent Students**: Shows who is missing
- **Live Updates**: Real-time statistics refresh

### 5. Stop Monitoring
- Click "Stop Monitoring" to end session
- View final attendance report

## 🔧 System Architecture

### Backend (Flask)
- **app.py**: Main Flask application with SocketIO
- **AttendanceSystem Class**: Handles face recognition and monitoring
- **WebSocket Integration**: Real-time updates to frontend

### Frontend (HTML/CSS/JS)
- **login.html**: Authentication page
- **dashboard.html**: Main monitoring interface
- **Bootstrap 5**: Responsive design
- **Socket.IO**: Real-time communication

### Data Flow
1. **Enrollment**: Students registered via `enrollment_maker.py`
2. **Storage**: Face encodings saved in `face_encodings.pkl`
3. **Loading**: System loads encodings on startup
4. **Monitoring**: Real-time face matching against database
5. **Reporting**: Attendance data displayed in web interface

## 📊 Reports & Analytics

### Real-time Statistics
- **Total Enrolled**: Number of registered students
- **Present Today**: Students marked present
- **Absent Today**: Students not detected
- **Attendance Rate**: Percentage calculation

### Detailed Reports
- **Present Students Table**: Name, ID, timestamp
- **Absent Students Table**: Name, ID
- **Live Detection Feed**: Current face detections

### Export Options
- CSV reports can be generated (future enhancement)
- PDF reports (future enhancement)

## 🔒 Security Features

- **Session Management**: Secure user sessions
- **Password Hashing**: Werkzeug security
- **CSRF Protection**: Flask-WTF integration ready
- **Input Validation**: Form validation

## 🛠️ Technical Details

### Dependencies
- **Flask**: Web framework
- **Flask-SocketIO**: Real-time communication
- **OpenCV**: Computer vision
- **face_recognition**: Face detection & recognition
- **Bootstrap 5**: Frontend framework

### API Endpoints
- `GET /`: Redirect to login/dashboard
- `GET/POST /login`: Authentication
- `GET /dashboard`: Main interface
- `GET /start_monitoring`: Start attendance monitoring
- `GET /stop_monitoring`: Stop monitoring
- `GET /get_report`: Get attendance data
- `GET /logout`: End session

### WebSocket Events
- `attendance_update`: Real-time detection updates
- `connect/disconnect`: Client connection management

## 🚨 Troubleshooting

### Common Issues

**"Webcam not accessible"**
- Ensure webcam is connected and not used by other apps
- Check camera permissions in browser

**"No students loaded"**
- Run `enrollment_maker.py` first to enroll students
- Check `face_encodings.pkl` exists

**"Login fails"**
- Use default credentials: admin/admin123
- Check password is correct

**"Page not loading"**
- Ensure Flask app is running on port 5000
- Check firewall/antivirus blocking

### Debug Mode
Run with debug enabled:
```bash
set FLASK_ENV=development
.venv\Scripts\python.exe app.py
```

## 🔄 Future Enhancements

- [ ] **Multi-camera support**
- [ ] **Email notifications for absences**
- [ ] **Advanced analytics and charts**
- [ ] **Mobile app companion**
- [ ] **Database integration (PostgreSQL/MySQL)**
- [ ] **User role management**
- [ ] **Attendance history and trends**
- [ ] **Export to PDF/Excel**
- [ ] **REST API for integrations**

## 📞 Support

For issues or questions:
1. Check the troubleshooting section
2. Ensure all dependencies are installed
3. Verify webcam permissions
4. Check console for error messages

---

**🎯 Your modern attendance system is ready! Open `http://localhost:8000` and start monitoring attendance with style!**