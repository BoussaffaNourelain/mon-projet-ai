# detect_mask_mysql.py
from ultralytics import YOLO
import cv2
import numpy as np
import mysql.connector
from datetime import datetime

# --- Configuration ---
img_path = "static/uploads/test.png"  # chemin de l'image
model_path = "yolov8_model/yolov8n.pt"  # modèle YOLOv8
mysql_config = {
    "host": "localhost",
    "user": "root",
    "password": "",  # ton mot de passe MySQL (XAMPP/WAMP)
    "database": "mask_detection"
}

# --- Charger le modèle YOLOv8 ---
model = YOLO(model_path)

# --- Lire l'image ---
img = cv2.imread(img_path)
if img is None:
    print("Image introuvable ! Vérifie le chemin :", img_path)
    exit()

# --- Détection ---
results = model.predict(img)

# --- Filtrer uniquement les personnes (classe 0) ---
people_boxes = []
for r in results:
    for box, cls in zip(r.boxes.xyxy, r.boxes.cls):
        if int(cls) == 0:  # classe 0 = person
            people_boxes.append(box.tolist())

print(f"Nombre de personnes détectées : {len(people_boxes)}")
print("Boxes :", people_boxes)

# --- Simuler statut masque/non-masque ---
status_list = ["masque", "non-masque"]
detections = []
for box in people_boxes:
    status = np.random.choice(status_list)
    detections.append({"box": box, "status": status})

for det in detections:
    print("Status :", det["status"], "Box :", det["box"])

# --- Insérer les résultats dans MySQL ---
try:
    conn = mysql.connector.connect(**mysql_config)
    cursor = conn.cursor()
    
    for det in detections:
        sql = "INSERT INTO detections (image, timestamp, status, boxes) VALUES (%s, %s, %s, %s)"
        val = (
            img_path,
            datetime.now(),
            det["status"],
            str(det["box"])
        )
        cursor.execute(sql, val)
    
    conn.commit()
    print("Insertions MySQL terminées.")

except mysql.connector.Error as err:
    print("Erreur MySQL :", err)

finally:
    if cursor: cursor.close()
    if conn: conn.close()

# --- Annoter et afficher l'image ---
annotated_img = img.copy()
for box in people_boxes:
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

cv2.imshow("Personnes détectées", annotated_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
