import cv2
from ultralytics import YOLO
import mediapipe as mp
import numpy as np

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
    )

# YOLOv8 model
model = YOLO("yolov8n.pt")

capture = cv2.VideoCapture(0) # default cam

def get_head_pitch(landmarks, img_w, img_h):
    # Heuristic: compare nose to eyes
    # Normalized coordinates converted to pixels
    def lm(id):
        pt = landmarks[id]
        return np.array([pt.x * img_w, pt.y * img_h])
    nose = lm(1)
    left_eye = lm(33)
    right_eye = lm(263)

    eye_center = (left_eye + right_eye) / 2.0
    # dy measures how much lower nose is than eyes
    dy = nose[1] - eye_center[1]
    # rough estimation of looking down
    return dy

while True:
    # read frame from cam
    ret, frame = capture.read()
    if not ret or frame is None:
        print("Frame grab failed; retrying…")
        capture.release()
        capture = cv2.VideoCapture(0)
        continue
    
    h, w, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Face mesh
    face_results = face_mesh.process(frame_rgb)
    head_down_score = 0.0

    # Check for face
    if face_results.multi_face_landmarks:
        # iterate specific landmarks detected
        for face_landmarks in face_results.multi_face_landmarks:
            head_down_score = get_head_pitch(face_landmarks.landmark, w, h)

            # Draw face bounding circle
            for idx in [1, 33, 263]:
                lm = face_landmarks.landmark[idx]
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (cx, cy), 3, (0, 255, 0), -1)
            
            cv2.putText(frame, f"pitch_score: {head_down_score:.1f}",
                (20, h-20), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0, 255, 0), 2)

    # RGB YOLO
    results = model(frame, imgsz=640, verbose=False)

    # phone bool
    phone_detected = False

    # model results nested arrays
    for r in results:
        boxes = r.boxes
        for box in boxes:
            # classification info
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            # class ID 67 = "cell phone"
            if class_id == 67 and confidence > 0.1:
                phone_detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f"Phone {confidence:.2f}", (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    # Tunable Rule
    looking_down = head_down_score > 80 # adjustable

    if looking_down:
        cv2.putText(frame, "LOOKING DOWN", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    if phone_detected:
        cv2.putText(frame, "PHONE DETECTED", (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    if phone_detected or looking_down:
        cv2.putText(frame, "LIKELY PHONE USE", (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    
    cv2.imshow("Phone-use prototype", frame)
    # waits for 'q' press to exit
    if (cv2.waitKey(1) & 0xFF) == ord('q'):
        break

capture.release()
cv2.destroyAllWindows()