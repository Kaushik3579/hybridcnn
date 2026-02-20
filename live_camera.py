import cv2
from ultralytics import YOLO

# -------- CONFIG --------
# Set MODEL_PATH to your custom YOLOv8 weights (e.g., 'yolov11.pt' if you trained with Ultralytics YOLOv8 API)
MODEL_PATH = 'yolov11.pt'  # Replace with your custom weights file
FRAME_WIDTH = 640
# ------------------------

def main():
    # Load YOLOv8 model with custom weights
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Camera not accessible")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.resize(
            frame,
            (FRAME_WIDTH, int(frame.shape[0] * FRAME_WIDTH / frame.shape[1]))
        )

        # Run YOLOv8 inference
        results = model(frame)[0]

        display = frame.copy()
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            label = model.names[cls]
            text = f"{label} {conf:.2f}"

            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            (tw, th), _ = cv2.getTextSize(
                text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                display,
                (x1, y1),
                (x1 + tw + 4, y1 + th + 6),
                (0, 255, 0),
                -1
            )
            cv2.putText(
                display,
                text,
                (x1 + 2, y1 + th + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1
            )

        cv2.imshow("YOLOv8 Live Detection", display)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
