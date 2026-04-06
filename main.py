import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision       #modul untuk memanggil class seperti HandLandmarker
from mediapipe.tasks.python import BaseOptions  #Memberi tahu model ada di mana

#Open Cam
cap = cv2.VideoCapture(0)

#buat blueprint AI (menyimpan konfigurasi AI yang mau kita gunakan)
options = vision.HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    num_hands=2
)

#Inisialisasi model AInya
hand_landmarker = vision.HandLandmarker.create_from_options(options)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)

    # KONVERSI WARNA (BGR -> RGB)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    #bungkus gambar + kasih tahu format warna
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    # Model AI mulai memproses gambar
    result = hand_landmarker.detect(mp_image)
    
   #mendeteksi tangan
    if result.hand_landmarks:
        #blok loop untuk jumlah tangan
        for hand_landmarks in result.hand_landmarks:                                #for variabel in sesuatu_yang_bisa_diulang:
            h, w, _ = frame.shape
            points = []
        
            for landmark in hand_landmarks:
                cx = int(landmark.x * w)
                cy = int(landmark.y * h)
                points.append((cx, cy))
                cv2.circle(frame, (cx, cy), 5, (0, 0, 200), -1)

            connections = [
                (0,1),(1,2),(2,3),(3,4),
                (0,5),(5,6),(6,7),(7,8),
                (5,9),(9,10),(10,11),(11,12),
                (9,13),(13,14),(14,15),(15,16),
                (13,17),(17,18),(18,19),(19,20),
                (0,17)
            ]

            for start, end in connections:
                cv2.line(frame, points[start], points[end], (255, 0, 0), 2)


    # ==============================
    # MENAMPILKAN HASIL KE LAYAR
    # ==============================

    
    cv2.imshow("Hand Tracking", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
