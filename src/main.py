
import cv2

from detector import detect_faces
from recognizer import train_recognizer, recognize_face


def main():
    print("Loading face recognition model...")

    try:
        recognizer, label_names = train_recognizer()
    except (ValueError, FileNotFoundError) as error:
        print(f"Training error: {error}")
        return

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Could not access webcam.")
        return

    print("AI Face Recognition System started.")
    print("Press Q to exit.")

    while True:
        success, frame = camera.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)

        faces, gray = detect_faces(frame)

        recognized_count = 0
        unknown_count = 0

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]

            name, confidence = recognize_face(
                recognizer,
                label_names,
                face
            )

            if name == "Unknown":
                color = (0, 0, 255)
                unknown_count += 1
            else:
                color = (0, 255, 0)
                recognized_count += 1

            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                color,
                2
            )

            cv2.putText(
                frame,
                name,
                (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

        cv2.putText(
            frame,
            f"Recognized: {recognized_count}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Unknown: {unknown_count}",
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )

        cv2.imshow("AI Face Recognition System", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
