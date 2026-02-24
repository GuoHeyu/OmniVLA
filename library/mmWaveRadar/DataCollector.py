# from EyeTracker_tobii_fusion import EyeTrackerTobiiFusion
from EyeTracker_pupil_lab import EyeTrackerPupilLab
from Radar_TR24 import Radar
import pickle, time, threading

import cv2

from helpers.fft_spectrum import *


data_worker_flag = True # flag to stop data collection

# thread for data collection
# The worker thread below fetches data from eye tracker and radar, then put them into a data list.
def collector_run(data_collector):
    while True:
        print("")
        print("data worker running...")
        # time.sleep(0.1)
        # global data_worker_flag
        if data_worker_flag == False:
            break

        data_collector.record_data_frame()
        print("Data worker put a frame. data list size: {}".format(len(data_collector.data_list)))

        time.sleep(1/data_collector.fps / 2) # sleep half of frame time to wait for radar, but also make sure no radar data gets dropped.

    print("data worker stopped.")

from enum import Enum, auto
class DC_Mode(Enum):
    WAIT = auto()
    CALI = auto()
    MAIN = auto()

class DataCollector:
    def __init__(self, eye_tracker=None, radar=None, data_filename="data_list.pkl", fps = 100, setup_info = None, record_video=True):

        try:
            self.radar = Radar() if not radar else radar

            # self.eye_tracker = EyeTrackerTobiiFusion() if not eye_tracker else eye_tracker
            self.eye_tracker = EyeTrackerPupilLab() if not eye_tracker else eye_tracker
        except Exception as e:
            print("Error: {}".format(e))
            print("Please check the connection of eye tracker and radar!")
            exit(1)

        # Data list to store data

        # Store data frames in a list
        self.data_lock = threading.Lock() # lock to avoid race condition
        self.data_list = []

        # Open the data file descripter for writing.
        self.data_filename = data_filename
        self.data_file_d = open(data_filename, "wb") if data_filename else None
        
        self.data_filename_cali = "./" + data_filename.split(".")[1] + "_cali.pkl" if data_filename else None
        self.data_file_cali_d = open(self.data_filename_cali, "wb") if data_filename else None

        self.data_filename_video = "./" + data_filename.split(".")[1] + "_video.mov" if data_filename else None
        fourcc = cv2.VideoWriter_fourcc(*'jpeg')  # Using codec
        self.data_file_video_d = cv2.VideoWriter(self.data_filename_video, fourcc, 30, (1600, 1200)) if data_filename else None
        self.scene_video_frame_ct = 0
        self.scene_cam_buf = None


        self.frame_count = 0
        self.start_t = time.perf_counter() # This is an accurate time stamp. But no reference point, only relative time diff.
        self.utc_start_t = time.time() # this time is not accurate. But has a reference point. on Windows, 10ms error!!
        self.utc_date_t = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

        # store meta data for the date set file.
        self.data_info = {
            "utc_date": self.utc_date_t,
            "utc_time": self.utc_start_t,
            "start_perf_c": self.start_t,
            "pupil_time_offset": self.eye_tracker.clock_time_offset,
            "pupil_cam_calibration": self.eye_tracker.scene_cam_calibration,
            "radar_config": self.radar.config,
            "exp_setup": setup_info,
        }
        if self.data_filename:
            pickle.dump(self.data_info, self.data_file_d)
            pickle.dump(self.data_info, self.data_file_cali_d)

        # for fps calculation
        self.cur_time = time.perf_counter()

        self.radar_spectrogram_mat = []

        self.worker = threading.Thread(target=collector_run, args=(self,))
        self.worker.start()

        # This fps is not accurate. The worker collects at a max rate of 2* fps.
        # The actual collection fps should be bounded by radar fps.
        self.fps = fps

        # Whether record video from the scene camera.
        self.record_video = record_video

        # This mode is used to control the data collection file saving.
        # We either wait for user keyboard input, or save calibration data file or main training/testing data files.
        self.mode = DC_Mode.WAIT # default mode is wait.

    def get_mode(self):
        return self.mode

    def set_mode(self, mode):
        # Before changing the mode, save the data file if it is not empty.
        with self.data_lock:
            data_len = len(self.data_list)
        if data_len > 0:
            # This will either save data to a file or clear the data list.
            self.save_data_file()
        
        print("Data collector mode changed from {} to {}".format(self.mode, mode))
        self.mode = mode

    def __del__(self):
        print("Data collector cleaning up ...")
        if self.data_file_d:
            self.data_file_d.close()
        if self.data_file_cali_d:
            self.data_file_cali_d.close()
        if self.data_file_video_d:
            self.data_file_video_d.release()
        
        del self.eye_tracker
        del self.radar

    def record_data_frame(self):
        start_t = time.perf_counter()
        eye_tracker = self.eye_tracker
        radar = self.radar

        # get radar data
        radar_data = radar.get_radar_frame_list()
        print("Radar data takes {} s".format(time.perf_counter() - start_t))

        # assuming eye data has little wait time, so behind the radar data to minimize lag.
        # get eye data
        gaze_data = eye_tracker.get_gaze_data_list()
        print("Gaze data takes {} s".format(time.perf_counter() - start_t))
        eye_image_data = eye_tracker.get_eye_image_list()
        print("Eye image data takes {} s".format(time.perf_counter() - start_t))

        # Encode eye image data as jpeg format to save space.
        print("Encoding eye image data ...")
        # Skipped due to slow encoding speed which affects video frame capture.
        # for eye_img_frame in eye_image_data:
        #     # Using PNG for lossless compression.
        #     result, eye_img_frame["eye_image_bgr"] = cv2.imencode('.png', eye_img_frame["eye_image_bgr"])
        #     if result == False:
        #         print("Failed to encode eye image data!")
        #         assert False
        print("Eye image data encoding takes {} s".format(time.perf_counter() - start_t))

        cur_data_frame = {
            "gaze": gaze_data,
            "eye_image": eye_image_data,
            "radar": radar_data,
            # "radar": radar_data["raw_frame"],
            # "radar_time_stamp": radar_data["time_stamp"],
            "record_time_stamp": time.perf_counter(),
        }
        if self.record_video == True:
            scene_cam_data = eye_tracker.get_scene_cam_frame()
            print("Scene cam data takes {} s".format(time.perf_counter() - start_t))
            cur_data_frame["scene"] = scene_cam_data
            # Save frame data as video here
            if scene_cam_data is not None:
                self.scene_cam_buf = scene_cam_data["scene_cam_bgr"] # save the scene cam frame to a buffer.
                if self.data_file_video_d:
                    print("Saving scene video frame .. ")
                    tmp_t = time.perf_counter()
                    self.data_file_video_d.write(scene_cam_data["scene_cam_bgr"])
                    # Replace the scene_cam_bgr with the video frame count so that we can identify the frame.
                    cur_data_frame["scene"]["scene_cam_bgr"] = self.scene_video_frame_ct
                    self.scene_video_frame_ct += 1
                    print("Save frame takes {} s".format(time.perf_counter() - tmp_t))

        with self.data_lock:
            # Append data to data list
            self.data_list.append(cur_data_frame)

        self.frame_count += 1

        # print current fps and save data to file every a batch of frames
        frame_interval = 50
        if self.frame_count % frame_interval == 0:
            # print some data content here for debugging
            # print("gaze left: {}, right: {}".format(gaze_data["left_gaze_point_on_display_area"], gaze_data["right_gaze_point_on_display_area"]))
            print("current data collection fps: {}".format(frame_interval / (time.perf_counter() - self.cur_time)))
            self.cur_time = time.perf_counter()

            # save data to file
            self.save_data_file()

        print("data collector record data takes {} s".format(time.perf_counter() - start_t))

        return cur_data_frame

    def get_scene_cam_buf(self):
        return self.scene_cam_buf

    def get_scene_cam_frame(self):
        frame = self.eye_tracker.get_scene_cam_frame()
        if frame is None:
            return None
        else:
            return frame["scene_cam_bgr"] # return BGR pixels

    def get_latest_data(self):
        newest_frame = None
        while newest_frame is None:
            with self.data_lock:
                print("Data collector sending latest data of {} frames.".format(len(self.data_list)))
                newest_frame = self.data_list[-1] if len(self.data_list) > 0 else None

            if newest_frame is None:
                print("data collector is empty. waiting for new data...")
                time.sleep(0.02)
                continue
            
            if len(newest_frame["radar"]) == 0:
                print("radar data is empty. waiting for new data...")
                newest_frame = None
                time.sleep(0.02)

        # if not empty then return the latest frame
        self.update_states(newest_frame)
        return newest_frame

    # def save_scene_video(self, data_list):
    #     if "scene" not in data_list[0]:
    #         print("No scene data in the data list. Skip saving scene video.")
    #         return

    #     for data_frame in data_list:
    #         if data_frame["scene"] is not None:
    #             # scene_cam_frame = data_frame["scene"]["scene_cam_bgr"]
    #             # self.data_file_video_d.write(scene_cam_frame)

    #             # clear the scene data to save memory.
    #             data_frame["scene"]["scene_cam_bgr"] = self.data_filename_video
    #         else:
    #             print("No scene frame available. Skip this frame.")

    # def flush_video_buf(self):
    #     if len(self.video_frame_buf) == 0:
    #         return

    #     # save video
    #     cur_t = time.perf_counter()
    #     print("Saving video to {}".format(self.data_filename_video))
    #     for frame in self.video_frame_buf:
    #         self.data_file_video_d.write(frame)
    #     self.video_frame_buf = []
    #     print("Video saved, took {} s".format(self.data_filename_video, time.perf_counter() - cur_t))       

    def save_data_file(self):
        # If we in wait mode or do not have a data file name, then skip saving.
        if self.mode == DC_Mode.WAIT or self.data_file_d is None:
            print("Waiting or No data file name provided. Skipping saving...")
            with self.data_lock:
                # Clear data list after saving.
                self.data_list = []
            return False
        
        # Save data as calibration data.
        if self.mode == DC_Mode.CALI:
            with self.data_lock:
                # NOTE: Save large data to file may take a long time. Should keep the data list short!
                assert len(self.data_list) > 0, "No data to save!"
                pickle.dump(self.data_list, self.data_file_cali_d)
                print("data saved to {}".format(self.data_filename_cali))
                self.data_list = []
            return True

        with self.data_lock:
            # NOTE: Save large data to file may take a long time. Should keep the data list short!
            assert len(self.data_list) > 0, "No data to save!"
            assert len(self.data_list) < 1000, "Data list too long! Saving data takes a long time!"
            # save data to file (<filename>.pkl)
            pickle.dump(self.data_list, self.data_file_d)
            print("data saved to {}".format(self.data_filename))
            # Clear data list after saving.
            self.data_list = []
        return True

    @staticmethod
    def radar_data_preprocess(data_frame):
        # radar data pre here...
        # frame has dimension num_rx_antennas x num_chirps_per_frame x num_samples_per_chirp
        # a list for multiple TX antennas
        radar_frame = data_frame["radar"]


    def update_radar_spectrogram(self, data_frame):
        # radar data processing here...
        # frame has dimension num_rx_antennas x num_chirps_per_frame x num_samples_per_chirp
        # a list for multiple TX antennas
        radar_frame = data_frame["radar"]

        formatted_frame = np.array( [radar_frame[0]["raw_frame"], radar_frame[0]["raw_frame1"]] ) # one TX for now. TODO: 2 tx
        formatted_frame = formatted_frame.reshape(-1, formatted_frame.shape[-2], formatted_frame.shape[-1]) # [num of channels x num of chirps x num of samples]
        # formatted_frame = formatted_frame[:,0,:] # get the first chirp for now.

        # combine multiple chirps
        # This does not increase resolution, only inserting zeros to the fft results.
        formatted_frame = formatted_frame.reshape(formatted_frame.shape[0], -1)
        # formatted_frame = formatted_frame.mean(axis=1) # average all the chirps

        range_fft = compute_range_fft(formatted_frame)

        max_frame_len = 300
        if len(self.radar_spectrogram_mat) > max_frame_len:
            self.radar_spectrogram_mat = self.radar_spectrogram_mat[-int(max_frame_len):]

        self.radar_spectrogram_mat.append(range_fft)

    def get_radar_spectrogram(self):

        if len(self.radar_spectrogram_mat) == 0:
            return None

        # stack up, list to array
        spectro_mat = np.stack(self.radar_spectrogram_mat, axis=-1)
        print("Current radar spectrogram shape: {}".format(spectro_mat.shape))

        # Cut out the long distance part of the radar fft
        spectro_mat = spectro_mat[:, :64, :]

        # Save a background spectrogram.
        # if len(self.radar_spectrogram_mat) > 100 and  len(self.radar_spectrogram_mat) < 200:
        #     with open("./spectro_mat_background.pkl", "wb") as f:
        #         pickle.dump(spectro_mat.mean(axis=-1), f)

        # load saved background spectrogram. Background means the measurement when no user is wearing, the glasses should hang in the air to avoid any nearby reflection.abs
        # with open("./spectro_mat_background.pkl", "rb") as f:
        #     spectro_mat_background = pickle.load(f)

        # # try diff spectrogram.
        # spectro_mat = np.diff(spectro_mat, axis=-1)
        # spectro_mat = spectro_mat - np.expand_dims(spectro_mat_background, -1) # subtract the background frame

        # processed_fft = np.abs(range_fft)
        spectro_mat = 20*np.log10(np.abs(spectro_mat) + 1e-3) # add a small value to avoid very small values
        # processed_fft = np.angle(range_fft) # angle(<complex number>)
        print("processed fft max val {} and min val {}".format(np.max(spectro_mat), np.min(spectro_mat)))


        print("Current radar spectrogram shape: {}".format(spectro_mat.shape))
        return spectro_mat


    # after each data collection, update some internal states here...
    def update_states(self, data_frame):
        self.update_radar_spectrogram(data_frame)

    def stop_worker(self):
        print("Stopping data collector worker...")
        global data_worker_flag
        data_worker_flag = False
        self.worker.join()
        print("Data collector worker stopped.")

if __name__ == "__main__":
    num_frames = 200

    data_collector = DataCollector(fps=100, data_filename="test_data_list.pkl")

    for i in range(num_frames):
        print("\n data collector frame#{}".format(i))

        data_collector.get_latest_data()
        data_collector.get_radar_spectrogram()
        time.sleep(1/50)

    # Because data_collector is passed to the child thread, need to call this stop_worker explictly. calling del would not work.
    data_collector.stop_worker()
    del data_collector
