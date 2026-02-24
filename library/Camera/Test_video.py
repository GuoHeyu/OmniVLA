import cv2
import time

def print_available_cameras(max_idx=10):
    for i in range(max_idx):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            print(f"Camera {i} is available.")
            cap.release()
        else:
            print(f"Camera {i} is not available.")


def video_demo():
    # run 'v4l2-ctl --list-devices' in terminal to find the USB camera index
    capture = cv2.VideoCapture(0) # 8 is your 2K USB Camera

    # 设置新的分辨率 (try higher resolution since it's a 2K camera)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1920) # 设置宽度为1920
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080) # 设置高度为1080
    
    width = capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print(f"当前分辨率: {width}x{height}")

    while True:
        ret, frame = capture.read() # 读取摄像头画面
        frame = cv2.flip(frame, 1) # 将图像左右翻转
        cv2.imshow("video", frame) # 显示视频
        if cv2.waitKey(50) == 27: # 按下ESC键退出
            break
    print(frame.shape) # 打印图像的形状
    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    print_available_cameras()
    print("\n")
    video_demo()  # Test your USB camera