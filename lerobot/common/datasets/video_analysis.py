import cv2

video_path = "/home/msrawireless/.cache/huggingface/lerobot/data_collection/grasp_2_cam_2/videos/chunk-000/observation.images.front/episode_000018.mp4"  # Replace with your video file path
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Error: Could not open video file.")
else:
    # Get the total number of frames
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Total number of frames: {total_frames}")

    cap.release()