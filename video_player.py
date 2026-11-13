
import cv2


def play_videos(video_paths):
    for video_path in video_paths:
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print("Error: Could not open video:", video_path)
            continue

        print("Playing:", video_path)

        while True:
            ret, frame = cap.read()

            if not ret:
                break

            cv2.imshow("Sign Language Video", frame)

            if cv2.waitKey(25) & 0xFF == ord('q'):
                break

        cap.release()
    cv2.destroyAllWindows()
