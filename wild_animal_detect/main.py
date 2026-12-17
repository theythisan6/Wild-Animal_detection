import cv2
from ultralytics import YOLO
import math

model = YOLO('yolov8n.pt')

domestic_ids = [15, 16, 18, 19] # Cat, Dog, Horse, Sheep, Cow
wild_ids = [14, 17,20, 21, 22, 23]     # Bird, Elephant, Bear, Zebra, Giraffe

target_classes = domestic_ids + wild_ids

cap = cv2.VideoCapture(0)

cap.set(3, 1280)
cap.set(4, 720)


while True:
    success, img = cap.read()
    if not success:
        break

    results = model(img, stream=True, classes=target_classes, verbose=False)

    for r in results:
        boxes = r.boxes

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            cls = int(box.cls[0])
            conf = math.ceil((box.conf[0] * 100)) / 100
            class_name = model.names[cls]

            animal_type = "Unknown"
            color = (255, 255, 255) # Default white

            if cls in domestic_ids:
                animal_type = "DOMESTIC"
                color = (0, 255, 0) # Green for domestic
            elif cls in wild_ids:
                animal_type = "WILD"
                color = (0, 0, 255) # Red for wild
       
            # Draw Box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)

            # Draw Label
            label = f'{animal_type}: {class_name} {conf}'
            t_size = cv2.getTextSize(label, 0, fontScale=1, thickness=2)[0]
            c2 = x1 + t_size[0], y1 - t_size[1] - 3
            cv2.rectangle(img, (x1, y1), c2, color, -1, cv2.LINE_AA)  # Filled label box
            cv2.putText(img, label, (x1, y1 - 2), 0, 1, [255, 255, 255], thickness=2, lineType=cv2.LINE_AA)

    # Display the image
    cv2.imshow('Animal Detector', img)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
