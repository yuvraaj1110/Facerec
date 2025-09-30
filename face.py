import cv2
import face_recognition
import os
import numpy as np

# --- Load Known Faces ---
known_face_encodings = []
known_face_names = []

# Multiple images for the same person
images_with_names = {
    "/Users/yuvraajsuri/facetext/front.jpeg": "Manan",
    "/Users/yuvraajsuri/facetext/side1.jpeg": "Manan",
    "/Users/yuvraajsuri/facetext/side2.jpeg": "Manan",
    "/Users/yuvraajsuri/facetext/Manan1.jpeg": "Manan",
    "/Users/yuvraajsuri/facetext/Manan2.jpeg": "Manana",
}

for img_file, name in images_with_names.items():
    if os.path.exists(img_file):
        image = face_recognition.load_image_file(img_file)
        encodings = face_recognition.face_encodings(image)
        if len(encodings) > 0:
            known_face_encodings.append(encodings[0])
            known_face_names.append(name)
        else:
            print(f"⚠️ No face found in {img_file}")
    else:
        print(f"⚠️ File not found: {img_file}")

# --- Start Webcam ---
cap = cv2.VideoCapture("/Users/yuvraajsuri/facetext/testvideo.mp4")  # your video file

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Resize for speed
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    # Detect faces & encodings
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        # Compare with all known faces
        matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.5)
        name = "Unknown"

        face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        if len(face_distances) > 0:
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_face_names[best_match_index]

        # Scale back up
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # Draw rectangle + label
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.rectangle(frame, (left, bottom - 25), (right, bottom), (0, 255, 0), cv2.FILLED)
        cv2.putText(frame, name, (left + 6, bottom - 6),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 0, 0), 1)

    cv2.imshow("Face Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
