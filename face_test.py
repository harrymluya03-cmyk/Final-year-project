"""
Face Recognition Camera Test
============================
Tests face detection from ESP32-CAM.

Setup:
    1. Install Anaconda
    2. Run in Anaconda Prompt:
       conda create -n security python=3.10
       conda activate security
       conda install -c conda-forge dlib face_recognition
       pip install opencv-python flask flask-cors requests
    3. Add photos to 'known_faces' folder
    4. Update CAMERA_IP below
    5. Run: python face_test.py
"""

import cv2
import face_recognition
import numpy as np
import requests
import os
import time
from datetime import datetime

# ==================== CHANGE THIS ====================
CAMERA_IP = "172.16.89.125"  # Your ESP32-CAM IP address
# =====================================================

CAMERA_URL = f"http://{CAMERA_IP}/capture"
KNOWN_FACES_DIR = "known_faces"
TOLERANCE = 0.5

known_encodings = []
known_names = []

def load_faces():
    """Load known faces from folder"""
    global known_encodings, known_names
    known_encodings = []
    known_names = []
    
    if not os.path.exists(KNOWN_FACES_DIR):
        os.makedirs(KNOWN_FACES_DIR)
        print(f"\nCreated '{KNOWN_FACES_DIR}' folder.")
        print("Add photos of people you want to recognize (e.g., john.jpg)")
        return False
    
    print("\nLoading known faces...")
    for filename in os.listdir(KNOWN_FACES_DIR):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            path = os.path.join(KNOWN_FACES_DIR, filename)
            name = os.path.splitext(filename)[0].replace('_', ' ').title()
            
            try:
                image = face_recognition.load_image_file(path)
                encodings = face_recognition.face_encodings(image)
                if encodings:
                    known_encodings.append(encodings[0])
                    known_names.append(name)
                    print(f"  ✓ {name}")
                else:
                    print(f"  ✗ No face in {filename}")
            except Exception as e:
                print(f"  ✗ Error: {filename} - {e}")
    
    print(f"\nTotal: {len(known_names)} faces loaded")
    return len(known_names) > 0

def test_camera():
    """Test camera connection"""
    print(f"\nTesting camera at {CAMERA_IP}...")
    try:
        response = requests.get(CAMERA_URL, timeout=10)
        if response.status_code == 200 and len(response.content) > 1000:
            print(f"  ✓ Camera connected! ({len(response.content)} bytes)")
            return True
        else:
            print(f"  ✗ Invalid response")
            return False
    except requests.exceptions.Timeout:
        print(f"  ✗ Timeout - camera not responding")
    except requests.exceptions.ConnectionError:
        print(f"  ✗ Cannot connect - check IP address")
    except Exception as e:
        print(f"  ✗ Error: {e}")
    return False

def capture_frame():
    """Get one frame from camera"""
    try:
        response = requests.get(CAMERA_URL, timeout=10)
        if response.status_code == 200:
            arr = np.frombuffer(response.content, dtype=np.uint8)
            return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except:
        pass
    return None

def detect_faces(frame):
    """Detect and recognize faces"""
    small = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    
    locations = face_recognition.face_locations(rgb)
    if not locations:
        return [], frame
    
    encodings = face_recognition.face_encodings(rgb, locations)
    results = []
    
    for (top, right, bottom, left), encoding in zip(locations, encodings):
        top *= 2; right *= 2; bottom *= 2; left *= 2
        
        name = "Unknown"
        confidence = 0
        color = (0, 0, 255)  # Red
        
        if known_encodings:
            matches = face_recognition.compare_faces(known_encodings, encoding, TOLERANCE)
            if True in matches:
                distances = face_recognition.face_distance(known_encodings, encoding)
                best = np.argmin(distances)
                if matches[best]:
                    name = known_names[best]
                    confidence = 1 - distances[best]
                    color = (0, 255, 0)  # Green
        
        results.append({"name": name, "confidence": confidence})
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, f"{name} ({confidence:.0%})", (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return results, frame

def single_test():
    """Capture and analyze one frame"""
    print("\n" + "="*40)
    print("SINGLE CAPTURE")
    print("="*40)
    
    frame = capture_frame()
    if frame is None:
        print("Failed to capture!")
        return
    
    print(f"Captured: {frame.shape[1]}x{frame.shape[0]}")
    
    results, processed = detect_faces(frame)
    
    if results:
        print(f"\nFound {len(results)} face(s):")
        for r in results:
            status = "✓ KNOWN" if r['name'] != "Unknown" else "✗ UNKNOWN"
            print(f"  {r['name']} - {r['confidence']:.0%} - {status}")
    else:
        print("\nNo faces detected")
    
    cv2.imwrite("last_capture.jpg", processed)
    print("\nSaved: last_capture.jpg")

def continuous_mode():
    """Keep checking for faces"""
    print("\n" + "="*40)
    print("CONTINUOUS MODE")
    print("Press Ctrl+C to stop")
    print("="*40 + "\n")
    
    try:
        while True:
            frame = capture_frame()
            if frame is None:
                print(".", end="", flush=True)
                time.sleep(1)
                continue
            
            results, processed = detect_faces(frame)
            now = datetime.now().strftime("%H:%M:%S")
            
            if results:
                print(f"\n[{now}] Found {len(results)} face(s):")
                for r in results:
                    if r['name'] != "Unknown":
                        print(f"  ✓ {r['name']} ({r['confidence']:.0%}) - ACCESS GRANTED")
                    else:
                        print(f"  ✗ Unknown - ACCESS DENIED")
                cv2.imwrite("last_detection.jpg", processed)
            
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n\nStopped.")

def main():
    print("\n" + "="*40)
    print("   FACE RECOGNITION TEST")
    print("="*40)
    print(f"Camera: http://{CAMERA_IP}/capture")
    print("="*40)
    
    if not test_camera():
        print("\n⚠ Fix camera connection first!")
        print("  1. Check ESP32-CAM is powered on")
        print("  2. Check WiFi connection")
        print(f"  3. Verify IP: {CAMERA_IP}")
        return
    
    load_faces()
    
    while True:
        print("\n" + "-"*30)
        print("1. Single capture test")
        print("2. Continuous monitoring")
        print("3. Reload known faces")
        print("4. Exit")
        print("-"*30)
        
        choice = input("Choice (1-4): ").strip()
        
        if choice == "1":
            single_test()
        elif choice == "2":
            continuous_mode()
        elif choice == "3":
            load_faces()
        elif choice == "4":
            print("Goodbye!")
            break

if __name__ == "__main__":
    main()
