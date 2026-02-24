import time, pytz
import subprocess, re, cv2
from pprint import pprint
from datetime import datetime
import multiprocessing as mp
import ctypes

from pupil_labs.realtime_api.simple import discover_one_device, Device

# We use a separate thread to collect the eye/gaze data to a queue.
# This is to avoid blocking the main thread.
# Also decouples the FPS of the radar and main GUI thread.
data_bf_size = 1024 # just in case taking too much RAM..
q_waitout = 2
gaze_data_q = mp.Queue(maxsize=data_bf_size) # gaze data, eye image -- high speed, ~200fps
eye_image_data_q = mp.Queue(maxsize=data_bf_size) # eye image -- high speed, ~200fps
scene_cam_data_q = mp.Queue(maxsize=data_bf_size) # scene cam image -- low speed, ~30fps

# NOTE: The pupul lab library does not support multi-threading. If multiple threads try to get the same data stream, it will cause error!
# NOTE: time.sleep is not accurate for small time intervals. For win10, the actual time sleep can vary from 2-15ms if time.sleep(0.002). Not good for 200FPS gaze data collection.

pupil_worker_flag = mp.Event() # flag to stop pupil lab worker thread
scene_cam_worker_flag = mp.Event() # flag to stop pupil lab worker thread


# Solution from GPT-4 to prevent the win10 form putting the pupil worker into sleep.
# Define Windows API SetThreadExecutionState
ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
def prevent_sleep():
    ctypes.windll.kernel32.SetThreadExecutionState(
        ES_CONTINUOUS |
        ES_SYSTEM_REQUIRED
    )


def draw_time(frame, time):
    frame_txt_font_name = cv2.FONT_HERSHEY_SIMPLEX
    frame_txt_font_scale = 1.0
    frame_txt_thickness = 3

    # first line: frame index
    time = datetime.fromtimestamp(time, tz=pytz.timezone("US/Pacific"))
    frame_txt = str(time)

    cv2.putText(
        frame,
        frame_txt,
        (20, 50),
        frame_txt_font_name,
        frame_txt_font_scale,
        color=(255, 255, 255),
        thickness=frame_txt_thickness,
        lineType=cv2.LINE_8,
    )


# Radar worker thread fetches frame from the radar device using radar SDK.
def pupil_worker_run(gaze_data_q, eye_image_data_q, pupil_worker_flag, fps = 200):
    # make sure this process keeps running,
    # otherwise the OS may put it to sleep for a short while to let other processes run.
    prevent_sleep()

    pupil_device = get_eye_tracker(get_gateway_ip())
    if pupil_device == None:
        print("No device found!!")
        return None

    frame_ct = 0
    cur_t = time.perf_counter()
    while True:
        print("Pupil Lab worker running...")
        # time.sleep(0.1)
        start_t = time.perf_counter()

        # Check whether should stop
        if pupil_worker_flag.is_set():
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            pupil_device.close()
            break

        # Get the data from pupil lab device
        while True:
            try:
                gaze_data_obj = pupil_device.receive_gaze_datum()
                bgr_pixels, frame_datetime = pupil_device.receive_eyes_video_frame()
            except Exception as e:
                print("Pupil lab worker get data failed with: {}".format(e))
                time.sleep(0.005)
                continue
            
            break
        
        # NOTE: This part of data collection is supposed to be 200fps, but can be unstable. Sometime extra delay.
        print("pupil lab worker get data takes {} s".format(time.perf_counter() - start_t))

        # Plot eye image with cv2 every 10 frames
        frame_ct += 1
        if frame_ct % 20 == 0:
            print("Updating cv2 eye image frame {}".format(frame_ct))
            # draw_time(bgr_pixels, frame_datetime)
            cv2.imshow("Eyes Camera -- Press Esc to quit. ", bgr_pixels)
            if cv2.waitKey(1) & 0xFF == 27:
                break
            print("pupil lab worker FPS = {}".format(20/ (time.perf_counter() - cur_t) ))
            cur_t = time.perf_counter()


        # Add the gaze data to the queue
        if gaze_data_q.full():
            print("Gaze queue is full, dropping a frame.")
            gaze_data = gaze_data_q.get(timeout=q_waitout) # get a frame from the queue to make room for new one, otherwise it will block forever.
        gaze_data_q.put(gaze_data_obj, timeout=q_waitout)
        print("pupil lab worker put a gaze frame takes {} s".format(time.perf_counter() - start_t))

        # Add the eye image data to the queue
        eye_image_frame = {
            "eye_image_bgr": bgr_pixels,
            "eye_image_t": frame_datetime,
        }
        if eye_image_data_q.full():
            print("Eye image queue is full, dropping a frame.")
            eye_image_data_q.get(timeout=q_waitout) # get a frame from the queue to make room for new one, otherwise it will block forever.
        eye_image_data_q.put(eye_image_frame, timeout=q_waitout)

        print("pupil lab worker put a eye image frame takes {} s".format(time.perf_counter() - start_t))
        print("Pupil worker put a frame. Gaze Queue size: {} Eye image queue size: {}".format(gaze_data_q.qsize(), eye_image_data_q.qsize()))

        # time.sleep(1/fps / 2) # sleep half of frame time to wait for device, but also make sure no data gets dropped.

        print("Pupil lab worker each loop takes {} s".format(time.perf_counter() - start_t))


    print("Pupil worker stopped.")
    return

def scene_cam_worker_run(scene_cam_data_q, scene_cam_worker_flag, fps = 30):
    pupil_device = get_eye_tracker(get_gateway_ip())
    if pupil_device == None:
        print("No device found!!")
        return None

    frame_ct = 0
    cur_t = time.perf_counter()
    while True:
        print("Scene Camera worker running...")

        # Check whether should stop
        if scene_cam_worker_flag.is_set():
            cv2.destroyAllWindows()
            cv2.waitKey(1)
            pupil_device.close()
            break

        # Get the data from pupil lab device
        bgr_pixels, frame_datetime = pupil_device.receive_scene_video_frame()

        # Plot camera image with cv2
        draw_time(bgr_pixels, frame_datetime)
        # cv2.imshow("Scene Camera - Press ESC to quit", bgr_pixels)
        # if cv2.waitKey(1) & 0xFF == 27:
        #     break

        # Add the scene camera data to the queue
        scene_cam_frame = {
            "scene_cam_bgr": bgr_pixels,
            "scene_cam_t": frame_datetime,
        }
        if scene_cam_data_q.full():
            print("Scene camera queue is full, dropping a frame.")
            scene_cam_data_q.get(timeout=1) # get a frame from the queue to make room for new one, otherwise it will block forever.
        scene_cam_data_q.put(scene_cam_frame, timeout=q_waitout)

        print("Scene camera worker put a frame. Scene camera Queue size: {}".format(scene_cam_data_q.qsize()))

        frame_ct += 1
        if frame_ct % 50 == 0:
            print("Scene camera worker FPS = {}".format(50/ (time.perf_counter() - cur_t) ))
            cur_t = time.perf_counter()

        time.sleep(1/100) # sleep half of frame time to wait for device, but also make sure no data gets dropped.

    print("Scene camera stopped.")
    return

# Assuming we use the pupil lab phone device as hotspot, the computer connects to it.
def get_gateway_ip():
    """
    Find the default gateway IP address
    1. For Windows, use "route print" to get the ipv4 address of the first entry in table 0.0.0.0 (default) with mask 255.255.255.255
    2. For Linux, use "ip r", and find the line starting with "default via ... dev eth0". The last part is the ipv4 address of the default gateway.
    :return: str, e.g., '192.168.57.201'
    """
    # Find the gateway IP address
    try:
        # For Windows
        route_result = subprocess.check_output("route print", shell=True).decode()
        gateway_ip = re.search(r'0\.0\.0\.0\s+0\.0\.0\.0\s+([\d\.]+)', route_result).group(1)
    except:
        # For Linux
        route_result = subprocess.check_output("ip r", shell=True).decode()
        gateway_ip = re.search(r'default via ([\d\.]+)', route_result).group(1)
    return gateway_ip


# Get hardware eye tracker object.
def get_eye_tracker(ip_addr = "192.168.57.202"):
    # Need to connect to phone's hotspot. Company WiFi "metaguest" does not work.
    device = Device(address = ip_addr, port="8080")

    if device is None:
        print("No device found!!")
        return None

    print("Found pupil lab eye tracker ! ")
    print(f"Phone IP address: {device.phone_ip}")
    print(f"Phone name: {device.phone_name}")
    print(f"Battery level: {device.battery_level_percent}%")
    print(f"Free storage: {device.memory_num_free_bytes / 1024**3:.1f} GB")
    print(f"Serial number of connected glasses: {device.serial_number_glasses}")

    return device


class EyeTrackerPupilLab():
    '''Provides properties for the eye tracker.

    EyeTracker objects are either created from an address or returned in a tuple from @ref find_all_eyetrackers.
    '''

    def __init__(self):
        # Connect with the pupil lab device over wifi
        device = get_eye_tracker(get_gateway_ip())
        if device == None:
            print("No device found!!")
            return None

        # Estimate the time offset between the phone and the computer.
        estimate = device.estimate_time_offset()
        if estimate is None:
            device.close()
            raise SystemExit("Neon Companion app is too old")

        print(f"Mean time offset: {estimate.time_offset_ms.mean} ms")
        print(f"Mean roundtrip duration: {estimate.roundtrip_duration_ms.mean} ms")

        # Save the camera calibration params
        # https://pupil-labs-realtime-api.readthedocs.io/en/stable/examples/simple.html#camera-calibration
        calibration = device.get_calibration()

        print("Scene camera matrix:")
        print(calibration["scene_camera_matrix"][0])
        print("\nScene distortion coefficients:")
        print(calibration["scene_distortion_coefficients"][0])


        self.device = device
        # companion_app_time = external_clock_time - offset
        # offset = computer_clock_time - companion_app_time
        self.clock_time_offset = estimate.time_offset_ms.mean
        self.scene_cam_calibration = calibration

        self.pupil_worker = mp.Process(target=pupil_worker_run, args=(gaze_data_q, eye_image_data_q, pupil_worker_flag))
        self.pupil_worker.start()

        self.scene_cam_worker = mp.Process(target=scene_cam_worker_run, args=(scene_cam_data_q, scene_cam_worker_flag))
        self.scene_cam_worker.start()

        # wait for the pupil worker to establish connection.
        # Pupil lab will start a bunch of threads, so it takes a while to get the data.
        # time.sleep(5)
        while gaze_data_q.qsize() < 1:
            time.sleep(1) # wait



    # Must del threads, otherwise the worker threads will stop the process from ending.
    def __del__(self):
        global pupil_worker_flag
        global scene_cam_worker_flag

        print("Stopping Pupil workers...")
        pupil_worker_flag.set()
        scene_cam_worker_flag.set()

        self.pupil_worker.join(timeout=0.5)
        if self.pupil_worker.is_alive():
            print("Pupil worker is still running, killing it...")
            self.pupil_worker.terminate()
            self.pupil_worker.join()

        self.scene_cam_worker.join(timeout=0.5)
        if self.scene_cam_worker.is_alive():
            print("Scene camera worker is still running, killing it...")
            self.scene_cam_worker.terminate()
            self.scene_cam_worker.join()
        print("Pupil eye tracker object del done.")


    # return a dictionary of gaze data
    def get_gaze_data(self):
        # flush all data in the queue except one
        # then return the last one
        lag = gaze_data_q.qsize()
        # print("lagging = {}".format(lag))
        while lag > 1:
            gaze_data_q.get(timeout=q_waitout)
            lag -= 1
        return gaze_data_q.get(timeout=q_waitout)

    def get_gaze_data_list(self):
        gaze_data_list = []
        data_num = max(gaze_data_q.qsize(), 1)
        for _ in range(data_num):
            try:
                gaze_data = gaze_data_q.get(timeout=q_waitout) # This should not be blocked, otherwise radar fps is too low.
            except Exception as e:
                print("Get gaze data failed. {} return now with list_len = {}/{}".format(e, len(gaze_data_list), data_num))
                return gaze_data_list
            gaze_data_list.append(gaze_data)
        return gaze_data_list

    # Get the latest eye image frame.
    def get_eye_image_frame(self):
        # flush all data in the queue except one
        # then return the last one
        # this is to avoid the lagging of data
        lag = eye_image_data_q.qsize()
        while lag > 1:
            eye_image_data_q.get(timeout=q_waitout)
            lag -= 1
        return eye_image_data_q.get(timeout=q_waitout)

    # Get a list of eye image frames in the queue.
    def get_eye_image_list(self):
        eye_image_list = []
        data_num = max(eye_image_data_q.qsize(), 1)
        for _ in range(data_num):
            try:
                eye_image_frame = eye_image_data_q.get(timeout=q_waitout)
            except Exception as e:
                print("Get eye image failed. {} return now with list_len = {}/{}".format(e, len(eye_image_list), data_num))
                return eye_image_list
            eye_image_list.append(eye_image_frame)
        return eye_image_list

    # return a frame of scene camera (The view of glass user)
    # This data updates in low frequency, so should not wait for this one.
    def get_scene_cam_frame(self):
        # flush all data in the queue except one
        # then return the last one
        lag = scene_cam_data_q.qsize()
        if lag == 0:
            return None
        # print("lagging = {}".format(lag))
        while lag > 1:
            scene_cam_data_q.get(timeout=q_waitout)
            lag -= 1
        return scene_cam_data_q.get(timeout=q_waitout)





## Testing and example code
if __name__ == "__main__":
    eye_tracker = EyeTrackerPupilLab()


    for _ in range(1000):
        gaze = eye_tracker.get_gaze_data()
        pprint(gaze)
        eye_image = eye_tracker.get_eye_image_frame()
        print(eye_image)
        scene_cam_frame = eye_tracker.get_scene_cam_frame()
        print(scene_cam_frame)


    del eye_tracker
