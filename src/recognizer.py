
import cv2
import numpy as np
from pathlib import Path

FACE_SIZE = (200, 200)
CONFIDENCE_THRESHOLD = 70


def train_recognizer(dataset_dir="data/known_faces"):
    dataset_path = Path(dataset_dir)

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        "haarcascade_frontalface_default.xml"
    )

    training_faces = []
    training_labels = []
    label_names = {}

    person_folders = sorted(
        folder for folder in dataset_path.iterdir()
        if folder.is_dir()
    )

    for label, person_folder in enumerate(person_folders):
        label_names[label] = person_folder.name

        for image_path in person_folder.iterdir():
            image = cv2.imread(str(image_path))

            if image is None:
                continue

            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(50, 50)
            )

            if len(faces) == 0:
                continue

            # Select the largest detected face
            x, y, w, h = max(
                faces, key=lambda face: face[2] * face[3]
            )

            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, FACE_SIZE)

            training_faces.append(face)
            training_labels.append(label)

    if not training_faces:
        raise ValueError(
            "No usable faces found. Add face images to the dataset."
        )

    recognizer.train(
        training_faces,
        np.array(training_labels, dtype=np.int32)
    )

    print(f"Training completed: {len(training_faces)} images.")

    return recognizer, label_names


def recognize_face(recognizer, label_names, face):
    face = cv2.resize(face, FACE_SIZE)

    label, confidence = recognizer.predict(face)

    if confidence < CONFIDENCE_THRESHOLD:
        name = label_names.get(label, "Unknown")
    else:
        name = "Unknown"

    return name, confidence
