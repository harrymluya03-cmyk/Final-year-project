"""
IoT Security System with Human Detection & Telegram Alerts
==========================================================
FIXED: Alarm triggers for unknown faces AND perimeter humans
"""

from flask import Flask, render_template, Response, jsonify, request, send_from_directory
from flask_socketio import SocketIO
from flask_cors import CORS
import cv2
import numpy as np
import requests
import threading
import time
import os
import json
from datetime import datetime
from collections import deque

# Import human detector
from human_detector import (
    analyze_motion_event, 
    draw_detections, 
    load_model as load_human_detector,
    detect_humans
)

# Import face recognition
from face_recognizer import FaceRecognizer

# Import face recognizer
from face_recognizer import (
    get_recognizer,
    recognize_from_frame,
    FaceRecognizer
)

# =============================================================================
# CONFIGURATION
# =============================================================================
CONFIG = {
    # Network Configuration
    "ENTRANCE_CAM_IP": "192.168.4.1",
    "PERIMETER_CAM_IP": "192.168.4.3",
    "RELAY_IP": "192.168.4.4",
    "RELAY_ESP32_IP": "192.168.4.4",
    
    # Camera URLs
    "ENTRANCE_CAM_STREAM_URL": "http://192.168.4.1:81/stream",
    "ENTRANCE_CAM_CAPTURE_URL": "http://192.168.4.1/capture",
    "PERIMETER_CAM_STREAM_URL": "http://192.168.4.3:81/stream",
    "PERIMETER_CAM_CAPTURE_URL": "http://192.168.4.3/capture",
    
    # Relay URLs - All on 192.168.4.4
    "RELAY_DOOR_UNLOCK": "http://192.168.4.4/unlock",
    "RELAY_DOOR_LOCK": "http://192.168.4.4/lock",
    "RELAY_ALARM_ON": "http://192.168.4.4/alarm/on",
    "RELAY_ALARM_OFF": "http://192.168.4.4/alarm/off",
    
    # Motion Detection Settings
    "MOTION_SENSITIVITY": 25,
    "MOTION_THRESHOLD": 500,
    "MOTION_COOLDOWN": 5,
    
    # Human Detection Settings
    "HUMAN_DETECTION_ENABLED": True,
    "HUMAN_CONFIDENCE_THRESHOLD": 0.5,
    "HUMAN_MIN_AREA": 3000,
    "LOG_ANIMAL_DETECTIONS": True,
    
    # Face Recognition Settings
    "FACE_RECOGNITION_ENABLED": True,
    "FACE_MATCH_THRESHOLD": 0.363,
    "FACES_DIR": "known_faces",
    "FACE_DETECTION_INTERVAL": 0.5,
    "AUTO_LOCK_DELAY": 5,
    
    # ==========================================================================
    # ALARM SETTINGS
    # ==========================================================================
    "ALARM_ON_UNKNOWN_FACE": True,      # Trigger alarm for unknown faces at entrance
    "ALARM_ON_HUMAN_PERIMETER": True,   # Trigger alarm for humans on perimeter
    
    # Security
    "ADMIN_PIN": "1234",
    
    # General Settings
    "ALERT_SNAPSHOT_DIR": "alerts",
    "CAPTURES_DIR": "captures",
    
    # =========================================================================
    # TELEGRAM CONFIGURATION
    # =========================================================================
    "TELEGRAM_ENABLED": True,
    "TELEGRAM_BOT_TOKEN": "8509169526:AAEpqY2RdtaKItMSDT_NB0LlXi2WzmbiEfM",
    "TELEGRAM_CHAT_ID": "6034042138",
}

# =============================================================================
# FLASK APP SETUP
# =============================================================================
app = Flask(__name__)
app.config['SECRET_KEY'] = 'your-secret-key-change-this'
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# =============================================================================
# SYSTEM STATE
# =============================================================================
system_state = {
    # Camera status
    "entrance_cam_online": False,
    "perimeter_cam_online": False,
    "relay_online": False,
    
    # Monitoring status
    "monitoring_active": True,
    "face_recognition_active": True,
    
    # Door/Alarm status
    "door_locked": True,
    "alarm_active": False,
    "intruder_alert": False,
    
    # Motion detection
    "last_motion_time": 0,
    "motion_regions": [],
    "last_perimeter_frame": None,
    
    # Human detection
    "human_detection_enabled": True,
    "last_detection_result": None,
    "detections_for_display": [],
    
    # Face recognition
    "last_entrance_frame": None,
    "last_recognized_name": None,
    "last_recognition_time": 0,
    "face_cooldown": 3,
    
    # Activity log
    "activity_log": deque(maxlen=100),
    
    # Known faces
    "known_faces": [],
    
    # Face recognition
    "face_recognition_results": [],
}

# =============================================================================
# TELEGRAM NOTIFICATION FUNCTIONS
# =============================================================================
def send_telegram_message(message):
    """Send a text message to Telegram"""
    if not CONFIG.get("TELEGRAM_ENABLED", False):
        return False
    
    token = CONFIG.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = CONFIG.get("TELEGRAM_CHAT_ID", "")
    
    if not token or not chat_id or token == "YOUR_BOT_TOKEN_HERE" or chat_id == "YOUR_CHAT_ID_HERE":
        return False
    
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": message,
        "parse_mode": "HTML"
    }
    
    try:
        response = requests.post(url, data=payload, timeout=10)
        result = response.json()
        if result.get("ok"):
            print("   ✅ Telegram message sent")
            return True
        else:
            print(f"   ❌ Telegram error: {result.get('description', 'Unknown')}")
            return False
    except Exception as e:
        print(f"   ❌ Telegram error (no internet?): {e}")
        return False


def send_telegram_photo(image_path, caption=""):
    """Send a photo with caption to Telegram"""
    if not CONFIG.get("TELEGRAM_ENABLED", False):
        return False
    
    token = CONFIG.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = CONFIG.get("TELEGRAM_CHAT_ID", "")
    
    if not token or not chat_id or token == "YOUR_BOT_TOKEN_HERE" or chat_id == "YOUR_CHAT_ID_HERE":
        return False
    
    if not image_path:
        return send_telegram_message(caption)
    
    image_path = os.path.normpath(image_path)
    abs_path = os.path.abspath(image_path)
        
    if not os.path.exists(abs_path):
        return send_telegram_message(caption + "\n\n(Image not available)")
    
    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    
    try:
        with open(abs_path, "rb") as photo:
            payload = {"chat_id": chat_id, "caption": caption, "parse_mode": "HTML"}
            files = {"photo": photo}
            response = requests.post(url, data=payload, files=files, timeout=30)
            result = response.json()
            if result.get("ok"):
                print("   ✅ Telegram photo sent")
                return True
            return False
    except Exception as e:
        print(f"   ❌ Telegram photo error: {e}")
        return False


def alert_intrusion(camera_name, image_path=None, confidence=0):
    """Send intrusion alert"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    message = f"""🚨 <b>SECURITY ALERT</b> 🚨

<b>Event:</b> Human Detected
<b>Camera:</b> {camera_name}
<b>Confidence:</b> {confidence:.0%}
<b>Time:</b> {timestamp}

⚠️ Immediate attention required!"""
    
    if image_path:
        send_telegram_photo(image_path, caption=message)
    else:
        send_telegram_message(message)


def alert_access_granted(person_name):
    """Send notification when access granted"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    message = f"""✅ <b>ACCESS GRANTED</b>

<b>Person:</b> {person_name}
<b>Time:</b> {timestamp}
<b>Action:</b> Door unlocked"""
    send_telegram_message(message)


def alert_access_denied(image_path=None):
    """Send alert when unknown face detected"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    message = f"""⛔ <b>ACCESS DENIED - INTRUDER ALERT</b>

<b>Event:</b> Unknown person at entrance
<b>Time:</b> {timestamp}
<b>Action:</b> ALARM TRIGGERED

🚨 Intruder detected at entrance!"""
    
    if image_path:
        send_telegram_photo(image_path, caption=message)
    else:
        send_telegram_message(message)


def alert_alarm_triggered(reason="Unknown"):
    """Send notification when alarm triggered"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    message = f"""🔔 <b>ALARM ACTIVATED</b>

<b>Reason:</b> {reason}
<b>Time:</b> {timestamp}

Check the dashboard for details."""
    send_telegram_message(message)


def alert_system_status(status_message):
    """Send system status notification"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    message = f"""ℹ️ <b>SYSTEM STATUS</b>

<b>Status:</b> {status_message}
<b>Time:</b> {timestamp}"""
    send_telegram_message(message)


# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================
face_recognizer = None

def init_face_recognizer():
    global face_recognizer
    face_recognizer = FaceRecognizer(
        faces_dir=CONFIG['FACES_DIR'],
        match_threshold=CONFIG['FACE_MATCH_THRESHOLD']
    )
    return face_recognizer

def get_recognizer():
    global face_recognizer
    if face_recognizer is None:
        init_face_recognizer()
    return face_recognizer


def log_activity(event_type, message):
    """Log an activity event"""
    now = datetime.now()
    entry = {
        "timestamp": now.isoformat(),
        "time": now.strftime("%H:%M:%S"),
        "date": now.strftime("%Y-%m-%d"),
        "type": event_type.lower(),
        "message": message
    }
    system_state["activity_log"].appendleft(entry)
    print(f"[{entry['time']}] {event_type}: {message}")
    socketio.emit('activity_log', entry)


def capture_frame(url, timeout=5):
    """Capture a single frame from ESP32-CAM"""
    try:
        response = requests.get(url, timeout=timeout)
        if response.status_code == 200:
            img_array = np.frombuffer(response.content, dtype=np.uint8)
            frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            return frame
    except:
        pass
    return None


def save_alert_snapshot(frame, prefix):
    """Save snapshot when alert is triggered"""
    try:
        alert_dir = CONFIG["ALERT_SNAPSHOT_DIR"]
        os.makedirs(alert_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{prefix}_{timestamp}.jpg"
        filepath = os.path.normpath(os.path.join(alert_dir, filename))
        
        if frame is None or frame.size == 0:
            return None
        
        if cv2.imwrite(filepath, frame):
            print(f"📸 Snapshot saved: {filepath}")
            return filepath
        return None
    except Exception as e:
        print(f"❌ Failed to save snapshot: {e}")
        return None


def save_capture(frame, category):
    """Save a capture to the captures directory"""
    try:
        capture_dir = os.path.normpath(os.path.join(CONFIG['CAPTURES_DIR'], category))
        os.makedirs(capture_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{timestamp}.jpg"
        filepath = os.path.normpath(os.path.join(capture_dir, filename))
        
        if frame is None or frame.size == 0:
            return None
        
        if cv2.imwrite(filepath, frame):
            print(f"📸 Capture saved: {filepath}")
            return filepath
        return None
    except Exception as e:
        print(f"❌ Failed to save capture: {e}")
        return None


# =============================================================================
# RELAY CONTROL FUNCTIONS
# =============================================================================
def unlock_door():
    """Unlock the door via relay"""
    try:
        response = requests.get(CONFIG["RELAY_DOOR_UNLOCK"], timeout=5)
        if response.status_code == 200:
            system_state["door_locked"] = False
            system_state["relay_online"] = True
            log_activity("DOOR", "Door UNLOCKED")
            socketio.emit('door_status', {'locked': False})
            return True
    except Exception as e:
        print(f"❌ Failed to unlock door: {e}")
        system_state["relay_online"] = False
    return False


def lock_door():
    """Lock the door via relay"""
    try:
        response = requests.get(CONFIG["RELAY_DOOR_LOCK"], timeout=5)
        if response.status_code == 200:
            system_state["door_locked"] = True
            system_state["relay_online"] = True
            log_activity("DOOR", "Door LOCKED")
            socketio.emit('door_status', {'locked': True})
            return True
    except Exception as e:
        print(f"❌ Failed to lock door: {e}")
        system_state["relay_online"] = False
    return False


def trigger_alarm(reason="ALERT"):
    """Turn alarm ON"""
    print(f"\n🚨 TRIGGERING ALARM: {reason}")
    try:
        response = requests.get(CONFIG["RELAY_ALARM_ON"], timeout=5)
        if response.status_code == 200:
            system_state["alarm_active"] = True
            system_state["relay_online"] = True
            log_activity("ALARM", f"🚨 Alarm ACTIVATED - {reason}")
            socketio.emit('alarm_status', {'active': True, 'reason': reason})
            
            # Try to send Telegram (may fail without internet)
            alert_alarm_triggered(reason)
            
            print(f"   ✅ Alarm triggered successfully!")
            return True
        else:
            print(f"   ❌ Relay returned status: {response.status_code}")
    except Exception as e:
        print(f"   ❌ Failed to trigger alarm: {e}")
        system_state["relay_online"] = False
    return False


def stop_alarm():
    """Turn alarm OFF"""
    try:
        response = requests.get(CONFIG["RELAY_ALARM_OFF"], timeout=5)
        if response.status_code == 200:
            system_state["alarm_active"] = False
            system_state["relay_online"] = True
            log_activity("ALARM", "Alarm DEACTIVATED")
            socketio.emit('alarm_status', {'active': False})
            return True
    except Exception as e:
        print(f"❌ Failed to stop alarm: {e}")
        system_state["relay_online"] = False
    return False


def test_relay_connection():
    """Test if relay is reachable"""
    try:
        response = requests.get(f"http://{CONFIG['RELAY_IP']}/", timeout=3)
        system_state["relay_online"] = True
        return True
    except:
        system_state["relay_online"] = False
        return False


# =============================================================================
# PERIMETER MONITORING WITH HUMAN DETECTION
# =============================================================================
def perimeter_monitoring_thread():
    """Enhanced perimeter monitoring with human detection."""
    print("=" * 60)
    print("🚀 PERIMETER MONITORING STARTED")
    print("=" * 60)
    print("   ├── Motion Detection: ENABLED")
    print("   ├── Human Detection: ENABLED")
    print("   ├── Alarm on Human: " + ("YES ✓" if CONFIG.get("ALARM_ON_HUMAN_PERIMETER") else "NO"))
    print("   └── Animal Filter: ACTIVE")
    print("=" * 60)
    
    human_model = load_human_detector()
    model_loaded = human_model is not None
    
    if model_loaded:
        print("✅ Human detection model loaded")
    else:
        print("⚠️ Human detection model failed - basic mode")
    
    prev_frame = None
    consecutive_motion_frames = 0
    MOTION_CONFIRM_FRAMES = 3
    
    while system_state["monitoring_active"]:
        try:
            frame = capture_frame(CONFIG["PERIMETER_CAM_CAPTURE_URL"])
            
            if frame is None:
                system_state["perimeter_cam_online"] = False
                time.sleep(1)
                continue
            
            system_state["perimeter_cam_online"] = True
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (21, 21), 0)
            
            if prev_frame is None:
                prev_frame = gray
                continue
            
            # Motion Detection
            delta = cv2.absdiff(prev_frame, gray)
            thresh = cv2.threshold(delta, CONFIG["MOTION_SENSITIVITY"], 255, cv2.THRESH_BINARY)[1]
            thresh = cv2.dilate(thresh, None, iterations=2)
            
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            motion_detected = False
            motion_regions = []
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > CONFIG["MOTION_THRESHOLD"]:
                    motion_detected = True
                    (x, y, w, h) = cv2.boundingRect(contour)
                    motion_regions.append((x, y, w, h))
            
            system_state["motion_regions"] = motion_regions
            system_state["last_perimeter_frame"] = frame.copy()
            
            if motion_detected:
                consecutive_motion_frames += 1
            else:
                consecutive_motion_frames = 0
            
            # Human Detection (when motion confirmed)
            if consecutive_motion_frames >= MOTION_CONFIRM_FRAMES:
                current_time = time.time()
                
                if current_time - system_state["last_motion_time"] > CONFIG["MOTION_COOLDOWN"]:
                    system_state["last_motion_time"] = current_time
                    
                    print("\n" + "=" * 50)
                    print("📹 PERIMETER: MOTION DETECTED - Analyzing...")
                    
                    socketio.emit('motion_detected')
                    
                    if model_loaded and CONFIG.get("HUMAN_DETECTION_ENABLED", True):
                        result = analyze_motion_event(
                            frame, 
                            min_confidence=CONFIG.get("HUMAN_CONFIDENCE_THRESHOLD", 0.5)
                        )
                        
                        system_state["last_detection_result"] = result
                        system_state["detections_for_display"] = result["humans"] + result["animals"]
                        
                        print(f"   Result: {result['description']}")
                        
                        if result["should_alarm"]:
                            # ==========================================
                            # 🚨 HUMAN DETECTED ON PERIMETER - ALARM!
                            # ==========================================
                            confidence = result['humans'][0]['confidence']
                            
                            print("\n" + "!" * 50)
                            print("🚨 HUMAN DETECTED ON PERIMETER!")
                            print(f"   Confidence: {confidence:.0%}")
                            print("!" * 50)
                            
                            log_activity("INTRUDER_ALERT", f"🚨 HUMAN on perimeter! Confidence: {confidence:.0%}")
                            
                            system_state["intruder_alert"] = True
                            
                            # Save evidence
                            annotated = draw_detections(frame.copy(), result["humans"])
                            snapshot_path = save_alert_snapshot(annotated, "HUMAN_PERIMETER")
                            save_capture(annotated, "intruder")
                            
                            # TRIGGER ALARM!
                            if CONFIG.get("ALARM_ON_HUMAN_PERIMETER", True):
                                trigger_alarm("HUMAN_DETECTED_PERIMETER")
                            
                            # Send Telegram alert
                            alert_intrusion(
                                camera_name="Perimeter Camera",
                                image_path=snapshot_path,
                                confidence=confidence
                            )
                            
                            socketio.emit('intruder_alert', {
                                'type': 'human',
                                'camera': 'perimeter',
                                'message': result['description'],
                                'timestamp': datetime.now().isoformat(),
                                'confidence': confidence
                            })
                            
                        elif result["is_animal"]:
                            animal_types = [a["class"] for a in result["animals"]]
                            print(f"   🐕 Animal detected: {', '.join(animal_types)} - NO ALARM")
                            
                            if CONFIG.get("LOG_ANIMAL_DETECTIONS", True):
                                log_activity("ANIMAL", f"Animal on perimeter: {', '.join(animal_types)}")
                            
                        else:
                            print("   ❓ Unidentified motion")
                            log_activity("MOTION", "Unidentified motion on perimeter")
                    else:
                        # Basic mode - alarm on all motion
                        print("   ⚠️ Basic mode: Motion alarm")
                        log_activity("MOTION_ALERT", "Motion detected (basic mode)")
                        trigger_alarm("MOTION_DETECTED")
                    
                    print("=" * 50 + "\n")
                    consecutive_motion_frames = 0
            
            prev_frame = gray
            time.sleep(0.1)
            
        except Exception as e:
            print(f"❌ Perimeter error: {e}")
            import traceback
            traceback.print_exc()
            time.sleep(1)
    
    print("🛑 Perimeter monitoring stopped")


# =============================================================================
# ENTRANCE MONITORING WITH FACE RECOGNITION
# =============================================================================
def entrance_monitoring_thread():
    """Entrance camera monitoring with face recognition."""
    global face_recognizer
    
    print("=" * 60)
    print("🚀 ENTRANCE MONITORING STARTED")
    print("=" * 60)
    print("   ├── Face Detection: ENABLED")
    print("   ├── Face Recognition: ENABLED")
    print("   ├── Alarm on Unknown Face: " + ("YES ✓" if CONFIG.get("ALARM_ON_UNKNOWN_FACE") else "NO"))
    print("   └── Auto Door Unlock: ACTIVE")
    print("=" * 60)
    
    if face_recognizer is None:
        face_recognizer = init_face_recognizer()
    
    if not face_recognizer.model_loaded:
        print("⚠️ Face recognition models failed to load!")
        return
    
    last_unlock_time = 0
    UNLOCK_COOLDOWN = 10
    
    last_unknown_alert_time = 0
    UNKNOWN_ALERT_COOLDOWN = 30
    
    PROCESS_EVERY_N_FRAMES = 3
    frame_count = 0
    
    while system_state["monitoring_active"]:
        try:
            frame = capture_frame(CONFIG["ENTRANCE_CAM_CAPTURE_URL"])
            
            if frame is None:
                system_state["entrance_cam_online"] = False
                time.sleep(1)
                continue
            
            system_state["entrance_cam_online"] = True
            system_state["last_entrance_frame"] = frame.copy()
            
            frame_count += 1
            if frame_count % PROCESS_EVERY_N_FRAMES != 0:
                time.sleep(0.1)
                continue
            
            results = face_recognizer.recognize(frame)
            system_state["face_recognition_results"] = results
            
            if results:
                current_time = time.time()
                
                for result in results:
                    name = result['name']
                    authorized = result['authorized']
                    confidence = result['confidence']
                    
                    if authorized:
                        # ==========================================
                        # ✅ AUTHORIZED FACE - UNLOCK DOOR
                        # ==========================================
                        print(f"\n✅ AUTHORIZED: {name} ({confidence:.0%})")
                        
                        if current_time - last_unlock_time > UNLOCK_COOLDOWN:
                            last_unlock_time = current_time
                            
                            log_activity("ACCESS_GRANTED", f"✅ {name} authorized ({confidence:.0%})")
                            
                            annotated = face_recognizer.draw_results(frame.copy(), [result])
                            save_capture(annotated, "entrance")
                            
                            # Send Telegram
                            alert_access_granted(name)
                            
                            # Unlock door
                            print("🔓 Unlocking door...")
                            if unlock_door():
                                socketio.emit('face_detected', {
                                    'name': name,
                                    'authorized': True,
                                    'confidence': confidence,
                                    'timestamp': datetime.now().isoformat()
                                })
                                
                                # Auto-lock after delay
                                def auto_lock():
                                    time.sleep(CONFIG['AUTO_LOCK_DELAY'])
                                    lock_door()
                                    print("🔒 Door auto-locked")
                                
                                threading.Thread(target=auto_lock, daemon=True).start()
                        else:
                            remaining = UNLOCK_COOLDOWN - (current_time - last_unlock_time)
                            print(f"   (Cooldown: {remaining:.0f}s)")
                    
                    else:
                        # ==========================================
                        # ⛔ UNKNOWN FACE - INTRUDER ALERT!
                        # ==========================================
                        if current_time - last_unknown_alert_time > UNKNOWN_ALERT_COOLDOWN:
                            last_unknown_alert_time = current_time
                            
                            print("\n" + "!" * 50)
                            print("⛔ UNKNOWN FACE DETECTED - INTRUDER!")
                            print("!" * 50)
                            
                            log_activity("INTRUDER_ALERT", "⛔ Unknown face at entrance!")
                            
                            # Save intruder capture
                            annotated = face_recognizer.draw_results(frame.copy(), [result])
                            intruder_path = save_capture(annotated, "intruder")
                            save_alert_snapshot(annotated, "UNKNOWN_FACE")
                            
                            system_state["intruder_alert"] = True
                            
                            # ==========================================
                            # 🚨 TRIGGER ALARM FOR UNKNOWN FACE!
                            # ==========================================
                            if CONFIG.get("ALARM_ON_UNKNOWN_FACE", True):
                                print("🚨 Triggering alarm for unknown intruder!")
                                trigger_alarm("UNKNOWN_FACE_ENTRANCE")
                            
                            # Send Telegram alert
                            alert_access_denied(intruder_path)
                            
                            socketio.emit('face_detected', {
                                'name': 'INTRUDER',
                                'authorized': False,
                                'confidence': 0,
                                'timestamp': datetime.now().isoformat()
                            })
                            
                            socketio.emit('intruder_alert', {
                                'type': 'unknown_face',
                                'camera': 'entrance',
                                'message': 'Unknown person at entrance!',
                                'timestamp': datetime.now().isoformat()
                            })
                        else:
                            print("   (Unknown face - cooldown active)")
            
            time.sleep(0.1)
            
        except Exception as e:
            print(f"❌ Entrance error: {e}")
            import traceback
            traceback.print_exc()
            time.sleep(1)
    
    print("🛑 Entrance monitoring stopped")


# =============================================================================
# VIDEO STREAMING
# =============================================================================
def generate_entrance_frames():
    """Generate frames from entrance camera"""
    recognizer = get_recognizer()
    
    while True:
        frame = capture_frame(CONFIG["ENTRANCE_CAM_CAPTURE_URL"])
        if frame is not None:
            system_state["entrance_cam_online"] = True
            
            if recognizer and recognizer.initialized:
                faces = recognizer.detect_faces(frame)
                if faces:
                    last_name = system_state.get("last_recognized_name")
                    frame = recognizer.draw_recognition_result(frame, faces, last_name)
            
            _, buffer = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        else:
            system_state["entrance_cam_online"] = False
        time.sleep(0.1)


def generate_perimeter_frames():
    """Generate frames from perimeter camera"""
    while True:
        frame = capture_frame(CONFIG["PERIMETER_CAM_CAPTURE_URL"])
        if frame is not None:
            system_state["perimeter_cam_online"] = True
            _, buffer = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        else:
            system_state["perimeter_cam_online"] = False
        time.sleep(0.1)


def generate_motion_stream():
    """Generate perimeter stream with motion overlay"""
    while True:
        frame = system_state.get("last_perimeter_frame")
        
        if frame is not None:
            annotated = frame.copy()
            
            for (x, y, w, h) in system_state.get("motion_regions", []):
                cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(annotated, "MOTION", (x, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(annotated, timestamp, (10, annotated.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            _, buffer = cv2.imencode('.jpg', annotated)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        
        time.sleep(0.1)


def generate_ai_stream():
    """Generate perimeter stream with AI detection overlay"""
    while True:
        frame = system_state.get("last_perimeter_frame")
        
        if frame is not None:
            annotated = frame.copy()
            
            detections = system_state.get("detections_for_display", [])
            if detections:
                annotated = draw_detections(annotated, detections)
            
            for (x, y, w, h) in system_state.get("motion_regions", []):
                cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 1)
            
            ai_status = "AI: ACTIVE" if CONFIG.get("HUMAN_DETECTION_ENABLED", True) else "AI: OFF"
            cv2.putText(annotated, ai_status, (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (155, 89, 182), 2)
            
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            cv2.putText(annotated, timestamp, (10, annotated.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            _, buffer = cv2.imencode('.jpg', annotated)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        
        time.sleep(0.1)


# =============================================================================
# ROUTES - PAGES
# =============================================================================
@app.route('/')
def index():
    return render_template('index.html')


# =============================================================================
# ROUTES - VIDEO STREAMS
# =============================================================================
@app.route('/stream/entrance')
def stream_entrance():
    return Response(generate_entrance_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stream/perimeter')
def stream_perimeter():
    return Response(generate_perimeter_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stream/perimeter/motion')
def stream_perimeter_motion():
    return Response(generate_motion_stream(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/stream/perimeter/ai')
def stream_perimeter_ai():
    return Response(generate_ai_stream(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


# =============================================================================
# ROUTES - CAPTURE
# =============================================================================
@app.route('/capture/entrance')
def capture_entrance():
    frame = capture_frame(CONFIG["ENTRANCE_CAM_CAPTURE_URL"])
    if frame is not None:
        system_state["entrance_cam_online"] = True
        _, buffer = cv2.imencode('.jpg', frame)
        return Response(buffer.tobytes(), mimetype='image/jpeg')
    return "Camera offline", 503

@app.route('/capture/perimeter')
def capture_perimeter():
    frame = capture_frame(CONFIG["PERIMETER_CAM_CAPTURE_URL"])
    if frame is not None:
        system_state["perimeter_cam_online"] = True
        _, buffer = cv2.imencode('.jpg', frame)
        return Response(buffer.tobytes(), mimetype='image/jpeg')
    return "Camera offline", 503


# =============================================================================
# ROUTES - RELAY CONTROL
# =============================================================================
@app.route('/api/unlock', methods=['POST'])
def api_unlock():
    success = unlock_door()
    return jsonify({'success': success, 'locked': system_state['door_locked']})

@app.route('/api/lock', methods=['POST'])
def api_lock():
    success = lock_door()
    return jsonify({'success': success, 'locked': system_state['door_locked']})

@app.route('/api/alarm/on', methods=['POST'])
def api_alarm_on():
    success = trigger_alarm("MANUAL")
    return jsonify({'success': success, 'active': system_state['alarm_active']})

@app.route('/api/alarm/off', methods=['POST'])
def api_alarm_off():
    success = stop_alarm()
    return jsonify({'success': success, 'active': system_state['alarm_active']})

@app.route('/api/test_relay', methods=['POST'])
def api_test_relay():
    success = test_relay_connection()
    return jsonify({'success': success})

@app.route('/api/clear_alert', methods=['POST'])
def api_clear_alert():
    system_state["intruder_alert"] = False
    log_activity("SYSTEM", "Alerts cleared")
    return jsonify({'success': True})


# =============================================================================
# ROUTES - TELEGRAM
# =============================================================================
@app.route('/api/telegram/test', methods=['POST', 'GET'])
def test_telegram():
    success = send_telegram_message("🔔 <b>Test Alert</b>\n\nSecurity System connected!\n" + datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    return jsonify({'success': success})

@app.route('/api/telegram/status')
def telegram_status():
    token = CONFIG.get("TELEGRAM_BOT_TOKEN", "")
    chat_id = CONFIG.get("TELEGRAM_CHAT_ID", "")
    configured = bool(token and chat_id and token != "YOUR_BOT_TOKEN_HERE")
    return jsonify({
        'enabled': CONFIG.get("TELEGRAM_ENABLED", False),
        'configured': configured
    })

@app.route('/api/telegram/toggle', methods=['POST'])
def toggle_telegram():
    data = request.json or {}
    CONFIG["TELEGRAM_ENABLED"] = data.get('enabled', True)
    return jsonify({'success': True, 'enabled': CONFIG["TELEGRAM_ENABLED"]})


# =============================================================================
# ROUTES - DETECTION CONTROL
# =============================================================================
@app.route('/api/detection/status')
def detection_status():
    return jsonify({
        'enabled': CONFIG.get("HUMAN_DETECTION_ENABLED", True),
        'confidence_threshold': CONFIG.get("HUMAN_CONFIDENCE_THRESHOLD", 0.5),
        'alarm_on_human': CONFIG.get("ALARM_ON_HUMAN_PERIMETER", True),
        'alarm_on_unknown_face': CONFIG.get("ALARM_ON_UNKNOWN_FACE", True)
    })

@app.route('/api/detection/toggle', methods=['POST'])
def toggle_detection():
    data = request.json or {}
    CONFIG["HUMAN_DETECTION_ENABLED"] = data.get('enabled', True)
    return jsonify({'success': True, 'enabled': CONFIG["HUMAN_DETECTION_ENABLED"]})

@app.route('/api/detection/sensitivity', methods=['POST'])
def set_sensitivity():
    data = request.json or {}
    threshold = max(0.3, min(0.9, data.get('threshold', 0.5)))
    CONFIG["HUMAN_CONFIDENCE_THRESHOLD"] = threshold
    return jsonify({'success': True, 'threshold': threshold})


# =============================================================================
# ROUTES - SYSTEM STATUS
# =============================================================================
@app.route('/api/status')
def system_status():
    return jsonify({
        'entrance_cam_online': system_state['entrance_cam_online'],
        'perimeter_cam_online': system_state['perimeter_cam_online'],
        'relay_online': system_state['relay_online'],
        'door_locked': system_state['door_locked'],
        'alarm_active': system_state['alarm_active'],
        'monitoring_active': system_state['monitoring_active'],
        'human_detection_enabled': CONFIG.get("HUMAN_DETECTION_ENABLED", True),
        'face_recognition_enabled': CONFIG.get("FACE_RECOGNITION_ENABLED", True),
        'telegram_enabled': CONFIG.get("TELEGRAM_ENABLED", False),
        'intruder_alert': system_state['intruder_alert'],
        'alarm_on_unknown_face': CONFIG.get("ALARM_ON_UNKNOWN_FACE", True),
        'alarm_on_human_perimeter': CONFIG.get("ALARM_ON_HUMAN_PERIMETER", True)
    })

@app.route('/api/config')
def get_config():
    return jsonify({
        'ENTRANCE_CAM_IP': CONFIG['ENTRANCE_CAM_IP'],
        'PERIMETER_CAM_IP': CONFIG['PERIMETER_CAM_IP'],
        'RELAY_ESP32_IP': CONFIG['RELAY_IP'],
        'HUMAN_DETECTION_ENABLED': CONFIG.get("HUMAN_DETECTION_ENABLED", True),
        'ALARM_ON_UNKNOWN_FACE': CONFIG.get("ALARM_ON_UNKNOWN_FACE", True),
        'ALARM_ON_HUMAN_PERIMETER': CONFIG.get("ALARM_ON_HUMAN_PERIMETER", True)
    })


# =============================================================================
# ROUTES - ACTIVITY LOG
# =============================================================================
@app.route('/api/activity')
def get_activity():
    limit = request.args.get('limit', 20, type=int)
    return jsonify({'logs': list(system_state['activity_log'])[:limit]})

@app.route('/api/activity/clear', methods=['POST'])
def clear_activity():
    system_state['activity_log'].clear()
    return jsonify({'success': True})


# =============================================================================
# ROUTES - CAPTURES
# =============================================================================
@app.route('/api/captures/<category>')
def get_captures(category):
    limit = request.args.get('limit', 9, type=int)
    capture_dir = os.path.normpath(os.path.join(CONFIG['CAPTURES_DIR'], category))
    
    if not os.path.exists(capture_dir):
        return jsonify({'captures': []})
    
    files = sorted(os.listdir(capture_dir), reverse=True)[:limit]
    return jsonify({'captures': files})

@app.route('/captures/<category>/<filename>')
def serve_capture(category, filename):
    capture_dir = os.path.normpath(os.path.join(CONFIG['CAPTURES_DIR'], category))
    return send_from_directory(capture_dir, filename)


# =============================================================================
# ROUTES - FACE MANAGEMENT
# =============================================================================
@app.route('/api/verify_pin', methods=['POST'])
def verify_pin():
    data = request.json or {}
    if data.get('pin') == CONFIG['ADMIN_PIN']:
        recognizer = get_recognizer()
        known_faces = recognizer.get_known_names() if recognizer.initialized else []
        return jsonify({'success': True, 'known_faces': known_faces})
    log_activity("SECURITY", "Invalid PIN attempt")
    return jsonify({'success': False, 'error': 'Invalid PIN'})

@app.route('/api/faces', methods=['POST'])
def get_faces():
    data = request.json or {}
    if data.get('pin') != CONFIG['ADMIN_PIN']:
        return jsonify({'success': False, 'error': 'Invalid PIN'})
    recognizer = get_recognizer()
    known_faces = recognizer.get_known_names() if recognizer.initialized else []
    return jsonify({'success': True, 'known_faces': known_faces})

@app.route('/api/enroll', methods=['POST'])
def enroll_face():
    if request.form.get('pin') != CONFIG['ADMIN_PIN']:
        return jsonify({'success': False, 'error': 'Invalid PIN'})
    
    name = request.form.get('name', '').strip()
    if not name:
        return jsonify({'success': False, 'error': 'Name required'})
    
    if 'image' not in request.files:
        return jsonify({'success': False, 'error': 'Image required'})
    
    img_array = np.frombuffer(request.files['image'].read(), dtype=np.uint8)
    image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
    
    if image is None:
        return jsonify({'success': False, 'error': 'Invalid image'})
    
    os.makedirs(CONFIG['FACES_DIR'], exist_ok=True)
    filepath = os.path.normpath(os.path.join(CONFIG['FACES_DIR'], f"{name}.jpg"))
    cv2.imwrite(filepath, image)
    
    recognizer = get_recognizer()
    success, message = recognizer.enroll_face(name, image)
    
    if success:
        log_activity("FACE_ENROLLED", f"New face: {name}")
        return jsonify({'success': True, 'message': message})
    
    if os.path.exists(filepath):
        os.remove(filepath)
    return jsonify({'success': False, 'error': message})

@app.route('/api/face/delete/<name>', methods=['DELETE'])
def delete_face(name):
    data = request.json or {}
    if data.get('pin') != CONFIG['ADMIN_PIN']:
        return jsonify({'success': False, 'error': 'Invalid PIN'})
    
    recognizer = get_recognizer()
    recognizer.delete_face(name)
    
    filepath = os.path.normpath(os.path.join(CONFIG['FACES_DIR'], f"{name}.jpg"))
    if os.path.exists(filepath):
        os.remove(filepath)
    
    log_activity("FACE_DELETED", f"Face deleted: {name}")
    return jsonify({'success': True})


# =============================================================================
# ROUTES - BACKGROUND
# =============================================================================
@app.route('/api/background')
def get_background():
    bg_path = os.path.join('static', 'background.jpg')
    if os.path.exists(bg_path):
        return jsonify({'has_background': True, 'url': '/static/background.jpg'})
    return jsonify({'has_background': False})


# =============================================================================
# MAIN
# =============================================================================
if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("🔒 IoT SECURITY SYSTEM")
    print("   Face Recognition | Human Detection | Alarm System")
    print("=" * 60)
    print(f"📷 Entrance Camera: {CONFIG['ENTRANCE_CAM_IP']}")
    print(f"📷 Perimeter Camera: {CONFIG['PERIMETER_CAM_IP']}")
    print(f"🔌 Relay Controller: {CONFIG['RELAY_IP']}")
    print("-" * 60)
    print("🚨 ALARM TRIGGERS:")
    print(f"   • Unknown face at entrance: {'YES ✓' if CONFIG.get('ALARM_ON_UNKNOWN_FACE') else 'NO'}")
    print(f"   • Human on perimeter: {'YES ✓' if CONFIG.get('ALARM_ON_HUMAN_PERIMETER') else 'NO'}")
    print("-" * 60)
    print(f"📱 Telegram: {'ENABLED' if CONFIG.get('TELEGRAM_ENABLED') else 'DISABLED'}")
    print("   (Note: Requires internet connection)")
    print("=" * 60)
    
    # Create directories
    dirs = [
        CONFIG["ALERT_SNAPSHOT_DIR"],
        CONFIG["FACES_DIR"],
        CONFIG["CAPTURES_DIR"],
        os.path.join(CONFIG['CAPTURES_DIR'], "entrance"),
        os.path.join(CONFIG['CAPTURES_DIR'], "intruder"),
        os.path.join(CONFIG['CAPTURES_DIR'], "motion"),
        "static",
        "templates"
    ]
    for d in dirs:
        os.makedirs(os.path.normpath(d), exist_ok=True)
    
    # Start monitoring threads
    threading.Thread(target=entrance_monitoring_thread, daemon=True).start()
    threading.Thread(target=perimeter_monitoring_thread, daemon=True).start()
    
    log_activity("SYSTEM", "🚀 Security system started")
    
    # Startup Telegram (will fail without internet)
    if CONFIG.get("TELEGRAM_ENABLED"):
        alert_system_status("Security system started")
    
    print("\n🌐 Dashboard: http://localhost:5000")
    print("=" * 60 + "\n")

    socketio.run(app, host='0.0.0.0', port=5000, debug=False)