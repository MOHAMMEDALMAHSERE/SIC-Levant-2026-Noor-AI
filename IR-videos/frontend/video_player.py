def play_videos(video_paths):
    import cv2
    try:
        for path in video_paths:
            cap=cv2.VideoCapture(str(path))
            try:
                if not cap.isOpened():
                    print('Cannot open:',path); continue
                fps=cap.get(cv2.CAP_PROP_FPS) or 25
                delay=max(1,round(1000/fps)) if fps>0 else 40
                while True:
                    ok,frame=cap.read()
                    if not ok: break
                    cv2.imshow('Noor AI - ASL',frame)
                    if cv2.waitKey(delay)&255==ord('q'): return
            finally: cap.release()
    finally: cv2.destroyAllWindows()
