import cv2
import time
from src.detector import FaceDetector
from src.logger import log_event
from src.utils import save_snapshot

def main():
    cap = cv2.VideoCapture(0)
    detector = FaceDetector()

    previous_face_count = 0
    p_time = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame, bboxes = detector.detect_faces(frame)
        face_count = len(bboxes)

        if face_count > previous_face_count:
            save_snapshot(frame)
            log_event(face_count)

        previous_face_count = face_count

        if face_count > 0:
            cv2.putText(frame, f"ALERT: {face_count} Face(s) Detected",
                        (20, 70), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 255), 2)

        c_time = time.time()
        fps = 1 / (c_time - p_time) if p_time != 0 else 0
        p_time = c_time
        cv2.putText(frame, f"FPS: {int(fps)}",
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)

        cv2.imshow("AI Surveillance System", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()