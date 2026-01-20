"""
Face Recognition Camera Test
============================
Tests face detection from ESP32-CAM without relay control.
Just detects and identifies faces, prints results to console.

Usage:
    1. Add photos to 'known_faces' folder
    2. Update ESP32_CAM_IP below
    3. Run: python camera_face_test.py
"""

import cv2
import face_recognition
import numpy as np
import requests
import os
import time
from datetime import datetime

# ============== CONFIGURATION ==============
# Update this with your camera's IP address!
ESP32_CAM_IP = 172.16.241.94

# Camera URL - try /capture for still images
CAMERA_URL = f"http://{ESP32_CAM_IP}/capture"

# Folder with photos of known people
KNOWN_FACES_DIR = "known_faces"

# Recognition settings
RECOGNITION_TOLERANCE = 0.5  # Lower = more strict (0.4-0.6 recommended)

# ============== GLOBAL VARIABLES ==============
known_face_encodings = []
known_face_names = []

# ============== LOAD KNOWN FACES ==============
def load_known_faces():
    """Load face encodings from the known_faces directory"""
    global known_face_encodings, known_face_names
    
    if not os.path.exists(KNOWN_FACES_DIR):
        os.makedirs(KNOWN_FACES_DIR)
        print(f"\n[!] Created '{KNOWN_FACES_DIR}' folder.")
        print(f"[!] Add photos of people to recognize (e.g., john.jpg, mary.jpg)")
        return False
    
    print("\nLoading known faces...")
    
    for filename in os.listdir(KNOWN_FACES_DIR):
        if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
            filepath = os.path.join(KNOWN_FACES_DIR, filename)
            name = os.path.splitext(filename)[0].replace('_', ' ').title()
            
            try:
                image = face_recognition.load_image_file(filepath)
                encodings = face_recognition.face_encodings(image)
                
                if encodings:
                    known_face_encodings.append(encodings[0])
                    known_face_names.append(name)
                    print(f"  ✓ Loaded: {name}")
                else:
                    print(f"  ✗ No face found in: {filename}")
            except Exception as e:
                print(f"  ✗ Error loading {filename}: {e}")
    
    print(f"\nTotal known faces: {len(known_face_names)}")
    return len(known_face_names) > 0

# ============== TEST CAMERA CONNECTION ==============
def test_camera_connection():
    """Test if we can connect to the ESP32-CAM"""
    print(f"\nTesting connection to camera at {ESP32_CAM_IP}...")
    
    try:
        response = requests.get(CAMERA_URL, timeout=10)
        if response.status_code == 200:
            print(f"  ✓ Camera connected successfully!")
            print(f"  ✓ Received {len(response.content)} bytes")
            return True
        else:
            print(f"  ✗ Camera returned status code: {response.status_code}")
            return False
    except requests.exceptions.Timeout:
        print(f"  ✗ Connection timed out. Is the camera on?")
        return False
    except requests.exceptions.ConnectionError:
        print(f"  ✗ Cannot connect. Check IP address and network.")
        return False
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False

# ============== CAPTURE FRAME ==============
def capture_frame():
    """Capture a single frame from ESP32-CAM"""
    try:
        response = requests.get(CAMERA_URL, timeout=10)
        if response.status_code == 200:
            img_array = np.frombuffer(response.content, dtype=np.uint8)
            frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            return frame
    except Exception as e:
        print(f"Error capturing frame: {e}")
    return None

# ============== PROCESS FRAME FOR FACES ==============
def process_frame(frame):
    """Detect and recognize faces in a frame"""
    # Resize for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
    rgb_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    
    # Find faces
    face_locations = face_recognition.face_locations(rgb_frame)
    
    if not face_locations:
        return [], frame
    
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
    results = []
    
    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        # Scale back up face locations
        top *= 2
        right *= 2
        bottom *= 2
        left *= 2
        
        name = "Unknown"
        confidence = 0
        color = (0, 0, 255)  # Red for unknown
        
        if len(known_face_encodings) > 0:
            # Compare with known faces
            matches = face_recognition.compare_faces(
                known_face_encodings, 
                face_encoding,
                tolerance=RECOGNITION_TOLERANCE
            )
            
            if True in matches:
                face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                best_match_index = np.argmin(face_distances)
                
                if matches[best_match_index]:
                    name = known_face_names[best_match_index]
                    confidence = 1 - face_distances[best_match_index]
                    color = (0, 255, 0)  # Green for recognized
        
        results.append({
            "name": name,
            "confidence": confidence,
            "location": (top, right, bottom, left)
        })
        
        # Draw rectangle and name on frame
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.putText(frame, f"{name} ({confidence:.0%})", (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    return results, frame

# ============== SINGLE CAPTURE TEST ==============
def single_capture_test():
    """Capture one frame and analyze it"""
    print("\n" + "="*50)
    print("SINGLE CAPTURE TEST")
    print("="*50)
    
    frame = capture_frame()
    if frame is None:
        print("Failed to capture frame!")
        return
    
    print(f"Captured frame: {frame.shape[1]}x{frame.shape[0]} pixels")
    
    results, processed_frame = process_frame(frame)
    
    if results:
        print(f"\nFound {len(results)} face(s):")
        for i, face in enumerate(results, 1):
            status = "✓ RECOGNIZED" if face['name'] != "Unknown" else "✗ Unknown"
            print(f"  {i}. {face['name']} - {face['confidence']:.1%} confidence - {status}")
    else:
        print("\nNo faces detected in frame.")
    
    # Save the processed frame
    output_file = "last_capture.jpg"
    cv2.imwrite(output_file, processed_frame)
    print(f"\nSaved processed image to: {output_file}")
    
    return results

# ============== CONTINUOUS MONITORING ==============
def continuous_monitoring():
    """Continuously monitor camera for faces"""
    print("\n" + "="*50)
    print("CONTINUOUS MONITORING")
    print("Press Ctrl+C to stop")
    print("="*50 + "\n")
    
    frame_count = 0
    
    try:
        while True:
            frame = capture_frame()
            if frame is None:
                print(".", end="", flush=True)
                time.sleep(1)
                continue
            
            frame_count += 1
            results, processed_frame = process_frame(frame)
            
            timestamp = datetime.now().strftime("%H:%M:%S")
            
            if results:
                print(f"\n[{timestamp}] Frame #{frame_count} - Found {len(results)} face(s):")
                for face in results:
                    if face['name'] != "Unknown":
                        print(f"  ✓ {face['name']} ({face['confidence']:.1%}) - ACCESS GRANTED")
                    else:
                        print(f"  ✗ Unknown person - ACCESS DENIED")
                
                # Save frame with detection
                cv2.imwrite("last_detection.jpg", processed_frame)
            else:
                print(f"[{timestamp}] Frame #{frame_count} - No faces", end="\r")
            
            time.sleep(1)  # Check every 1 second
            
    except KeyboardInterrupt:
        print("\n\nMonitoring stopped.")

# ============== MAIN MENU ==============
def main():
    print("\n" + "="*50)
    print("   FACE RECOGNITION CAMERA TEST")
    print("="*50)
    print(f"Camera IP: {ESP32_CAM_IP}")
    print(f"Camera URL: {CAMERA_URL}")
    print("="*50)
    
    # Test camera connection
    if not test_camera_connection():
        print("\n[!] Cannot proceed without camera connection.")
        print("[!] Check that:")
        print("    1. ESP32-CAM is powered on")
        print("    2. It's connected to the same WiFi network")
        print(f"    3. IP address {ESP32_CAM_IP} is correct")
        return
    
    # Load known faces
    has_faces = load_known_faces()
    
    if not has_faces:
        print("\n[!] No known faces loaded!")
        print(f"[!] Add photos to '{KNOWN_FACES_DIR}' folder and restart.")
        print("[!] Continuing anyway - will detect faces but not recognize them.\n")
    
    # Menu
    while True:
        print("\n" + "-"*40)
        print("OPTIONS:")
        print("  1. Single capture test")
        print("  2. Continuous monitoring")
        print("  3. Reload known faces")
        print("  4. Exit")
        print("-"*40)
        
        choice = input("Enter choice (1-4): ").strip()
        
        if choice == "1":
            single_capture_test()
        elif choice == "2":
            continuous_monitoring()
        elif choice == "3":
            load_known_faces()
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Try again.")

# ============== RUN ==============
if __name__ == "__main__":
    main()
