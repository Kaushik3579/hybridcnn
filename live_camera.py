import cv2
import torch
import torchvision.transforms as transforms
from model import SimpleCNNDetector

# -------- CONFIG --------
CLASS_NAMES = ["background", "pedestrian", "traffic_sign", "vehicle"]

WINDOW_SIZE = 128
STEP_SIZE = 128                 # bigger step = faster
CONFIDENCE_THRESHOLD = 0.6
NMS_THRESHOLD = 0.4
FRAME_WIDTH = 640               # downscale frame
# ------------------------


# -------- SLIDING WINDOW --------
def sliding_window(image, step, window_size):
    for y in range(0, image.shape[0] - window_size, step):
        for x in range(0, image.shape[1] - window_size, step):
            yield x, y, image[y:y + window_size, x:x + window_size]


# -------- NON-MAXIMUM SUPPRESSION --------
def nms(boxes, scores, threshold):
    if len(boxes) == 0:
        return []

    boxes = torch.tensor(boxes, dtype=torch.float32)
    scores = torch.tensor(scores)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort(descending=True)

    keep = []

    while order.numel() > 0:
        i = order[0]
        keep.append(i.item())

        if order.numel() == 1:
            break

        xx1 = torch.maximum(x1[i], x1[order[1:]])
        yy1 = torch.maximum(y1[i], y1[order[1:]])
        xx2 = torch.minimum(x2[i], x2[order[1:]])
        yy2 = torch.minimum(y2[i], y2[order[1:]])

        w = torch.clamp(xx2 - xx1, min=0)
        h = torch.clamp(yy2 - yy1, min=0)

        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)

        order = order[1:][iou < threshold]

    return keep


# -------- MAIN --------
def main():
    # Device selection (Mac GPU / Windows GPU / CPU)
    device = (
        torch.device("cuda") if torch.cuda.is_available()
        else torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cpu")
    )

    print("Using device:", device)

    # Load trained model
    model = SimpleCNNDetector(num_classes=len(CLASS_NAMES))
    model.load_state_dict(torch.load("model.pth", map_location=device))
    model.to(device)
    model.eval()

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Camera not accessible")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize frame for speed
        frame = cv2.resize(
            frame,
            (FRAME_WIDTH, int(frame.shape[0] * FRAME_WIDTH / frame.shape[1]))
        )

        display = frame.copy()

        windows = []
        positions = []

        # Sliding window extraction
        for x, y, win in sliding_window(frame, STEP_SIZE, WINDOW_SIZE):
            if win.shape[:2] != (WINDOW_SIZE, WINDOW_SIZE):
                continue
            windows.append(transform(win))
            positions.append((x, y))

        boxes = []
        scores = []
        labels = []

        if windows:
            batch = torch.stack(windows).to(device)

            with torch.no_grad():
                outputs = model(batch)
                probs = torch.softmax(outputs, dim=1)
                confs, preds = torch.max(probs, dim=1)

            for (x, y), conf, pred in zip(positions, confs, preds):
                print(pred.item(), CLASS_NAMES[pred.item()], conf.item())
                label = CLASS_NAMES[pred.item()]
                if label != "background" and conf.item() > CONFIDENCE_THRESHOLD:
                    boxes.append([x, y, x + WINDOW_SIZE, y + WINDOW_SIZE])
                    scores.append(conf.item())
                    labels.append(label)

        # Apply NMS
        keep = nms(boxes, scores, NMS_THRESHOLD)

        # Draw final boxes
        for i in keep:
            x1, y1, x2, y2 = boxes[i]
            label = labels[i]
            score = scores[i]

            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                display,
                f"{label} ({score:.2f})",
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        cv2.imshow("Live Road Object Detection (Optimized + NMS)", display)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
