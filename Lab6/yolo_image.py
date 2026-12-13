# Zadanie 4.1 - pierwsza detekcja YOLO na pojedynczym zdjeciu
# Uzycie: python yolo_image.py motorcycle1.jpg
import sys
from pathlib import Path
from ultralytics import YOLO

image = sys.argv[1] if len(sys.argv) > 1 else "image.jpg"

model = YOLO("yolo11n.pt")

results = model(image)

results[0].show()

# result_motorcycle1.jpg, result_bicycle1.jpg, ...
out_name = f"result_{Path(image).stem}.jpg"
results[0].save(filename=out_name)
print(f"Zapisano: {out_name}")