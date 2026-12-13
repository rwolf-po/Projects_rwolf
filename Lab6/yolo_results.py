# Zadanie 4.2 - odczytywanie wynikow YOLO
# Uzycie: python yolo_results.py motorcycle.jpg
import sys
from ultralytics import YOLO

image = sys.argv[1] if len(sys.argv) > 1 else "image.jpg"

model = YOLO("yolo11n.pt")

results = model(image)

result = results[0]

print(f"--- {image} ---")
for box in result.boxes:

    class_id = int(box.cls[0])
    confidence = float(box.conf[0])

    class_name = model.names[class_id]

    print(
        f"Obiekt: {class_name}, "
        f"confidence: {confidence:.2f}"
    )