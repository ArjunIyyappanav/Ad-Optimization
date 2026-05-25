import cv2

def get_analysis_start(video_path,start_ratio=0.10):
    cap=cv2.VideoCapture(video_path)
    fps=cap.get(cv2.CAP_PROP_FPS)
    total_frames=cap.get(cv2.CAP_PROP_FRAME_COUNT)
    duration_seconds=total_frames/fps
    analysis_start=duration_seconds*start_ratio
    cap.release()
    return{
        "fps":fps,
        "duration":duration_seconds,
        "analysis_start":analysis_start
    }