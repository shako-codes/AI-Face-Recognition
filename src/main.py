
import cv2
from detector import detect_faces


def main():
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

        frame = detect_faces(frame)

        cv2.imshow("AI Face Recognition System", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
