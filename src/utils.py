import cv2
import os
from datetime import datetime

SNAPSHOT_DIR = "data/snapshots"

def save_snapshot(frame):
    if not os.path.exists(SNAPSHOT_DIR):
        os.makedirs(SNAPSHOT_DIR)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"{SNAPSHOT_DIR}/face_{timestamp}.jpg"
    cv2.imwrite(filename, frame)