from ultralytics import YOLO
import cv2
import numpy as np
import mysql.connector
from datetime import datetime
import os

# -----------------------------
# 1️⃣ Charger le modèle YOLOv8
# -----------------------------
model = YOLO("yolov8_model/yolov8n.pt")

# -----------------------------
# 2️⃣ Lire l'image
# -----------------------------
img_path = "static/uploads/test.png"
img = cv2.imread(img_path)
if img is None:
    print("Image introuvable :", img_path)
    exit()

# -----------------------------
# 3️⃣ Détection
# -----------------------------
results = model.predict(img)

# -----------------------------
# 4️⃣ Garder uniquement les personnes (classe 0)
# -----------------------------
people_boxes = []
for r in results:
    for box, cls in zip(r.boxes.xyxy, r.boxes.cls):
        if int(cls) == 0:
            people_boxes.append(box.tolist())

print("Personnes détectées :", len(people_boxes))

# -----------------------------
# 5️⃣ Annotation image
# -----------------------------
annotated_img = img.copy()
for box in people_boxes:
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
os.makedirs("static/annotated", exist_ok=True)

# Dossier images annotées
annotated_dir = "static/annotated"
os.makedirs(annotated_dir, exist_ok=True)

annotated_path = os.path.join(annotated_dir, os.path.basename(img_path))
cv2.imwrite(annotated_path, annotated_img)

print("Image annotée sauvegardée :", annotated_path)

# -----------------------------
# 6️⃣ Simulation masque / non-masque
# -----------------------------
status_list = ["masque", "non-masque"]
detections = []

for box in people_boxes:
    status = np.random.choice(status_list)
    detections.append({
        "box": box,
        "status": status
    })

# -----------------------------
# 7️⃣ Insertion MySQL
# -----------------------------
conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="",   # mot de passe XAMPP/WAMP (souvent vide)
    database="mask_detection"
)

cursor = conn.cursor()

for det in detections:
    sql = """
        INSERT INTO detections (image, timestamp, status, boxes)
        VALUES (%s, %s, %s, %s)
    """
    values = (
        annotated_path,
        datetime.now(),
        det["status"],
        str(det["box"])
    )
    cursor.execute(sql, values)

conn.commit()
cursor.close()
conn.close()

print("Insertion MySQL terminée avec succès.")
