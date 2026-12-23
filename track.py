"""YOLOv8 detection + Deep SORT tracking. Usage: python track.py [video_file]"""
import sys
import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLO

source = sys.argv[1] if len(sys.argv) > 1 else 0  # 0 = webcam
model = YOLO("yolov8n.pt")  # downloads on first run
tracker = DeepSort(max_age=30)
cap = cv2.VideoCapture(source)
if not cap.isOpened():
    sys.exit("Could not open video source")

while True:
    ok, frame = cap.read()
    if not ok:
        break
    detections = []
    for x1, y1, x2, y2, conf, cls in model(frame, verbose=False)[0].boxes.data.tolist():
        if conf > 0.4:
            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, model.names[int(cls)]))
    for t in tracker.update_tracks(detections, frame=frame):
        if not t.is_confirmed() or t.time_since_update > 0:
            continue
        x1, y1, x2, y2 = map(int, t.to_ltrb())
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{t.get_det_class()} ID {t.track_id}", (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.imshow("Tracking (press q to quit)", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
