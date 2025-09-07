import cv2
import mediapipe as mp
import numpy as np

# MediaPipe setup
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(refine_landmarks=True)
LEFT_EYE = [33, 133]
RIGHT_EYE = [362, 263]

def get_eye_center_x(landmarks, width, indices):
    return np.mean([landmarks[i].x for i in indices]) * width

def detect_focus(landmarks, width):
    left_x = get_eye_center_x(landmarks, width, LEFT_EYE)
    right_x = get_eye_center_x(landmarks, width, RIGHT_EYE)
    center_x = (left_x + right_x) / 2
    screen_center_x = width / 2
    offset = abs(center_x - screen_center_x)
    return offset < 60

cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    focused = False
    if results.multi_face_landmarks:
        for landmarks in results.multi_face_landmarks:
            focused = detect_focus(landmarks.landmark, w)

    # Create two copies for left and right views
    focused_view = frame.copy()
    distracted_view = frame.copy()

    # Add text to both sides
    cv2.putText(focused_view, "Focused ???", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    cv2.putText(distracted_view, "Distracted ???", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)

    # Highlight the correct state
    if focused:
        cv2.rectangle(focused_view, (0, 0), (w, h), (0, 255, 0), 10)
    else:
        cv2.rectangle(distracted_view, (0, 0), (w, h), (0, 0, 255), 10)

    # Stack both views side by side
    combined = np.hstack((focused_view, distracted_view))

    cv2.imshow("Concentration Tracker", combined)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()
