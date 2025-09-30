import cv2
import face_recognition
import numpy as np
import os

# Dictionary mapping names to their encoding files
people = {
    "Yuvraaj": "yuvraaj_master_encoding.npy",
    "Manan": "manan_master_encoding.npy",
    "kanav":"kanav_master_encoding.npy",
}

# Load all available encodings
known_face_encodings = []
known_face_names = []

for name, encoding_file in people.items():
    if os.path.exists(encoding_file):
        try:
            encoding = np.load(encoding_file)
            known_face_encodings.append(encoding)
            known_face_names.append(name)
            print(f"✅ Loaded encoding for {name}")
        except Exception as e:
            print(f"❌ Error loading encoding for {name}: {e}")
    else:
        print(f"⚠️  Encoding file not found for {name}: {encoding_file}")

if not known_face_encodings:
    raise FileNotFoundError("❌ No valid encoding files found. Please create encodings first.")

print(f"📋 Loaded {len(known_face_encodings)} person(s): {', '.join(known_face_names)}")

# Start webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("🎥 Starting webcam... Press 'q' to quit")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to read from webcam")
        break

    # Resize for speed
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Detect faces
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.5)
        name = "Unknown"

        # Use distance to decide best match
        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        if len(face_distances) > 0:
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_face_names[best_match_index]
                # Optional: Show confidence
                confidence = 1 - face_distances[best_match_index]
                name_with_confidence = f"{name} ({confidence:.2f})"
            else:
                name_with_confidence = name

        # Scale back up face coordinates
        top *= 4; right *= 4; bottom *= 4; left *= 4

        # Choose color based on recognition
        color = (0, 255, 0) if name != "Unknown" else (0, 0, 255)

        # Draw box + label
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
        
        # Use the name with confidence if available, otherwise just the name
        display_name = name_with_confidence if 'name_with_confidence' in locals() else name
        cv2.putText(frame, display_name, (left + 6, bottom - 6),
                    cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Live Face Detector", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Webcam closed")