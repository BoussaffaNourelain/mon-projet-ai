from flask import Flask, render_template, request, redirect, url_for
import os
from datetime import datetime
import cv2
import numpy as np
from ultralytics import YOLO
import mysql.connector

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = "static/uploads"
app.config['ANNOTATED_FOLDER'] = "static/annotated"
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['ANNOTATED_FOLDER'], exist_ok=True)

# Charger le modèle YOLO
model = YOLO("yolov8_model/yolov8n.pt")

# Connexion MySQL
def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="",  # Ton mot de passe MySQL
        database="mask_detection"
    )

# Page d'accueil + upload
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files['image']
        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            annotated_path, detections = detect_and_save(filepath)
            return render_template("result.html", image=annotated_path, detections=detections)
    return render_template("index.html")

# Fonction de détection
def detect_and_save(img_path):
    img = cv2.imread(img_path)
    results = model.predict(img)

    # Filtrer uniquement les personnes
    people_boxes = []
    for r in results:
        for box, cls in zip(r.boxes.xyxy, r.boxes.cls):
            if int(cls) == 0:
                people_boxes.append(box.tolist())

    # Annoter l'image avec couleur selon statut
    annotated_img = img.copy()
    status_list = ["masque", "non-masque"]
    detections = []
    for box in people_boxes:
        status = np.random.choice(status_list)
        detections.append({"box": box, "status": status})
        x1, y1, x2, y2 = map(int, box)
        color = (0, 255, 0) if status == "masque" else (0, 0, 255)
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated_img, status, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    # Sauvegarder image annotée
    annotated_path = os.path.join(app.config['ANNOTATED_FOLDER'], os.path.basename(img_path))
    cv2.imwrite(annotated_path, annotated_img)

    # Insérer dans MySQL
    conn = get_db_connection()
    cursor = conn.cursor()
    for det in detections:
        sql = "INSERT INTO detections (image, timestamp, status, boxes) VALUES (%s, %s, %s, %s)"
        val = (annotated_path.replace("\\", "/"), datetime.now(), det["status"], str(det["box"]))
        cursor.execute(sql, val)
    conn.commit()
    cursor.close()
    conn.close()

    return annotated_path.replace("\\", "/"), detections

# Historique
@app.route("/history")
def history():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM detections ORDER BY id DESC")
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    return render_template("history.html", rows=rows)

if __name__ == "__main__":
    app.run(debug=True)
