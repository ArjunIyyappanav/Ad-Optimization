import cv2
import time
import json
from utils.duration_calc import get_analysis_start
from utils.config import *

VIDEO_PATH="movie.mp4"

cap=cv2.VideoCapture(VIDEO_PATH)

video_info=get_analysis_start(VIDEO_PATH,START_ANALYSIS_RATIO)

original_fps=video_info["fps"]
analysis_start=video_info["analysis_start"]

frame_skip=max(int(original_fps/TARGET_FPS),1)

cap.set(cv2.CAP_PROP_POS_MSEC,analysis_start*1000)

frame_count=int(analysis_start*original_fps)

prev_hist=None
scene_changes=[]
last_ad_timestamp=None

start=time.time()

while True:
    ret,frame=cap.read()

    if not ret:
        break

    if frame_count%frame_skip!=0:
        frame_count+=1
        continue

    frame=cv2.resize(frame,(WIDTH,HEIGHT))

    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)

    hist=cv2.calcHist([hsv],[0,1],None,[50,60],[0,180,0,256])

    cv2.normalize(hist,hist)

    if prev_hist is not None:

        score=cv2.compareHist(
            prev_hist,
            hist,
            cv2.HISTCMP_BHATTACHARYYA
        )

        if score>THRESHOLD:

            timestamp=frame_count/original_fps

            if last_ad_timestamp is None or timestamp-last_ad_timestamp>=MIN_AD_GAP_SECONDS:

                scene_changes.append((timestamp,score))

                last_ad_timestamp=timestamp

                print(f"Candidate Ad Slot: {timestamp:.2f}s | Score={score:.3f}")

    prev_hist=hist
    frame_count+=1

cap.release()

runtime=time.time()-start

output=[]

for ts,score in scene_changes:
    output.append({
        "timestamp":ts,
        "score":float(score)
    })

with open("outputs/ad_slots.json","w") as f:
    json.dump(output,f,indent=4)

print(f"Runtime: {runtime:.2f}s")
print(f"Detected Slots: {len(scene_changes)}")