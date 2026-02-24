import sys
import cv2
import math, time, pdb
import numpy as np
from PyQt5.QtCore import QTimer, Qt, QUrl
from PyQt5.QtGui import QImage, QPixmap, QPainter
from PyQt5.QtWidgets import QApplication, QLabel, QGridLayout, QVBoxLayout, QHBoxLayout, QWidget, QMainWindow, QGraphicsView, QGraphicsScene, QGraphicsPixmapItem

# from matplotlib.figure import Figure
# from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanva

from DataCollector import DataCollector, DC_Mode
from ET_Dataset import *
from ET_NN_Models import *
from ET_NN_Models_eyeImg import *

# import debugpy
# debugpy.listen(("localhost", 5678))
# print("Waiting for debugger to attach...")
# debugpy.wait_for_client()
# print("Debugger attached")


## GUI helper functions
def set_video_Pixmap(video_label, frame):
    # Convert the frame to QImage
    rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb_image.shape
    bytes_per_line = ch * w
    q_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
    # print("Convert to QImage takes {} s".format(time.perf_counter() - v_frame_handling_s_t))

    # Display the frame in the QLabel
    video_label.setPixmap(QPixmap.fromImage(q_image))

def draw_circle(frame, center_x, center_y, radius=50, color="r", filled=False, thick=8):
    line_thick = -1 if filled else thick
    if color == "r":
        cv2.circle(frame, (center_x, center_y), radius, (0, 0, 255), line_thick)
    elif color == "g":
        cv2.circle(frame, (center_x, center_y), radius, (0, 255, 0), line_thick)
    elif color == "b":
        cv2.circle(frame, (center_x, center_y), radius, (255, 0, 0), line_thick)
    else:
        assert False, "color {} not supported".format(color)
    
    return frame

def draw_text_center(frame, frame_txt):
    frame_txt_font_name = cv2.FONT_HERSHEY_SIMPLEX
    frame_txt_font_scale = 2
    frame_txt_thickness = 4

    (text_width, text_height), _ = cv2.getTextSize(frame_txt, frame_txt_font_name, frame_txt_font_scale, frame_txt_thickness)
    # Calculate the text position so that it is centered
    text_x = (frame.shape[1] - text_width) // 2
    text_y = (frame.shape[0] + text_height) // 2

    cv2.putText(
        frame,
        frame_txt,
        (text_x, text_y),
        frame_txt_font_name,
        frame_txt_font_scale,
        color=(255, 255, 255),
        thickness=frame_txt_thickness,
        lineType=cv2.LINE_8,
    )


from enum import Enum, auto
# Mode of the guiding marker window
class videoW_Mode(Enum):
    WAIT_START = auto()
    CALI = auto()
    CALI_END = auto()
    PAUSE = auto()
    MAIN = auto()

class VideoWidget(QMainWindow):
    def __init__(self, data_collector, fps=30, et_model=None, scene_cam=False, guide_density=1, marker_duration=2, random_mark=False):
        super().__init__()

        # Set up the user interface
        self.setWindowTitle("Video Player with Gaze Marker")
        self.setGeometry(100, 100, 1600, 1200)
        self.central_widget = QWidget(self)
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout()
        self.central_widget.setLayout(self.layout)

        # Label to display the video frames
        self.video_label = QLabel(self)
        self.layout.addWidget(self.video_label)

        # Timer to update the video frames
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        # Update every X ms
        self.timer.setInterval(round(1000/fps))
        self.timer.start() 

        # Open video file
        self.cap = cv2.VideoCapture('CrabRave.mp4')

        self.data_collector = data_collector

        # Placeholder for gaze coordinates
        self.gaze_x = 0.5  # Normalized (0.0 to 1.0)
        self.gaze_y = 0.5  # Normalized (0.0 to 1.0)

        self.analysis_widget = AnalysisWidget(fps)
        self.analysis_widget.show()

        if guide_density > 0:
            self.guide_widget = GazeGuideWidget(fps, guide_density=guide_density, marker_duration=marker_duration, random_mark=random_mark)
            self.guide_widget.show()

        self.cur_time = time.perf_counter()
        self.fps = fps

        # NN model for gaze prediction
        self.et_model = et_model

        # Whether use video frame from the scene camera.
        self.use_scene_cam = scene_cam
        self.cur_video_frame = None

        # frame list cached to calculate inter-frame difference.
        self.frame_list_cache = []
        # gaze out cache to smooth the gaze prediction.
        # self.gaze_out_cache = []
        # self.gaze_cache_len = 5


    def update_frame(self):
        print("Curent QT update_frame fps is {0}".format(1/(time.perf_counter() - self.cur_time)))
        self.cur_time = time.perf_counter()

        # Reset timer at the begining to manurally enforce a constant update interval
        # TODO: Make sure the update_frame takes only a very short time.
        self.timer.stop()
        self.timer.start(round(1000/self.fps))
        # print("Reset timer takes {} s".format(time.perf_counter() - self.cur_time))

        # == IMPORTANT: Get data from the data collector (radar and eye tracker.) ====
        data_frame = self.data_collector.get_latest_data() # eye and radar data frame.

        print("Collect data takes {} s".format(time.perf_counter() - self.cur_time))

        # ==== Get the next frame from video file. ====
        frame = self.get_next_frame(data_frame)
        if frame is None:
            print("No frame from video file.")
            return
        print("Read video from opencv takes {} s".format(time.perf_counter() - self.cur_time))
        # TODO: optimize logic below for speed.

        pred_angles = [0, 0]
        radar_gaze_x, radar_gaze_y = 0, 0

        v_frame_handling_s_t = time.perf_counter()

        # Get the size of the QLabel
        label_width = self.video_label.width()
        label_height = self.video_label.height()

        # Resize the frame to fit the QLabel
        frame = cv2.resize(frame, (label_width, label_height))
        # print("Resize video frame takes {} s".format(time.perf_counter() - v_frame_handling_s_t))

        # get radar sensed gaze
        if self.et_model is not None:
            if self.et_model.type == "radar":
                # Get radar data
                # print(data_frame["radar"].shape)
                radar_frame_list = []
                for radar_frame in data_frame["radar"]:
                    radar_frame_list.append([radar_frame["raw_frame"], radar_frame["raw_frame1"]])
                assert len(radar_frame_list) > 0, "No radar frame in the data frame." 
                # Extend with the cached frames
                frame_list_long = self.frame_list_cache + radar_frame_list
                # process the frames to get the radar profile
                radar_profile = pre_process_radar_data(frame_list_long, data_mode="raw")
                # Update the cache
                self.frame_list_cache = radar_frame_list

                # Get the last prediction for gaze.
                # gaze_out = self.et_model.pred_gaze(radar_profile)[-1, :]
                gaze_out = self.et_model.pred_gaze(radar_profile).mean(dim=0)

                # self.gaze_out_cache.append(gaze_out)
                # self.gaze_out_cache = self.gaze_out_cache[-self.gaze_cache_len:] # keep the last 5 predictions
                # # Smooth the gaze prediction by taking the average of the last 5 predictions.
                # gaze_out = torch.mean(torch.stack(self.gaze_out_cache), dim=0)

            elif self.et_model.type == "eye":
                # Get eye image data
                eye_image = data_frame["eye_image"][0]["eye_image_bgr"][:, 192:, :] # right eye
                eye_image = cv2.cvtColor(eye_image, cv2.COLOR_BGR2RGB)
                eye_image = torch.tensor(eye_image).float()
                eye_image = eye_image.permute(2, 0, 1)
                eye_image = eye_image.unsqueeze(0)
                gaze_out = self.et_model.pred_gaze(eye_image)[0, :]
            else:
                raise ValueError("et_model type must be radar or eye")
            

            # # calculate gaze angles
            # pred_angles = calculate_angles_with_torch(gaze_out)
            # pred_angles = np.array([pred_angles[0].cpu().detach(), pred_angles[1].cpu().detach()])
            # print("Pred angles = {0}".format(pred_angles))

            # # calculate gaze coordinates on dispaly
            # radar_gaze_x, radar_gaze_y = gaze_vec_to_disp(gaze_out, data_frame["gaze"][0], self.data_collector.eye_tracker.get_display_area())
            # print("Pred gaze on display = {0}, {1}".format(radar_gaze_x, radar_gaze_y))

            radar_gaze_x, radar_gaze_y = gaze_out[0], gaze_out[1]

        # update gaze results from pupil lab glasses
        tmp_gaze_obj = data_frame["gaze"][0] # This may fail due to index out of range. But this should not happen unless pupil lab worker process stops working.
        self.gaze_x = tmp_gaze_obj.x / 1600
        self.gaze_y = tmp_gaze_obj.y / 1200

        frame = self.circle_on_frame(frame, self.gaze_x, self.gaze_y, "r")

        frame = self.circle_on_frame(frame, radar_gaze_x, radar_gaze_y, "b")

        set_video_Pixmap(self.video_label, frame)
        # print("Set pixmap takes {} s".format(time.perf_counter() - v_frame_handling_s_t))

        
        print("Update video frame takes {} s".format(time.perf_counter() - self.cur_time))
        
        self.analysis_widget.update_figures(self.data_collector)


        analysis_text = f"Gaze Location: ({self.gaze_x:.2f}, {self.gaze_y:.2f}) \
                          Right eye center: [{tmp_gaze_obj.eyeball_center_right_x:.1f}, {tmp_gaze_obj.eyeball_center_right_y:.1f}, {tmp_gaze_obj.eyeball_center_right_z:.1f}], \
                          right eye optica axis: [{tmp_gaze_obj.optical_axis_right_x:.1f}, {tmp_gaze_obj.optical_axis_right_y:.1f}, {tmp_gaze_obj.optical_axis_right_z:.1f}]"

        if self.et_model is not None:
            # pred_gaze = [radar_gaze_x, radar_gaze_y, pred_angles[0], pred_angles[1]]
            analysis_text += f" Predicted Gaze location ({radar_gaze_x:.1f}, {radar_gaze_y:.1f}) "


        self.analysis_widget.update_analysis_text(analysis_text)


        # Check guide widget mode and set the data collector mode accordingly.
        print("Checking guide widget mode {} and set the data collector mode accordingly.".format(self.guide_widget.win_mode))
        if self.guide_widget.win_mode == videoW_Mode.WAIT_START and self.data_collector.get_mode() != DC_Mode.WAIT:
            self.data_collector.set_mode(DC_Mode.WAIT)
        elif self.guide_widget.win_mode == videoW_Mode.CALI and self.data_collector.get_mode() != DC_Mode.CALI:
            self.data_collector.set_mode(DC_Mode.CALI)
        elif self.guide_widget.win_mode == videoW_Mode.CALI_END and self.data_collector.get_mode() != DC_Mode.WAIT:
            self.data_collector.set_mode(DC_Mode.WAIT)
        elif self.guide_widget.win_mode == videoW_Mode.MAIN and self.data_collector.get_mode() != DC_Mode.MAIN:
            self.data_collector.set_mode(DC_Mode.MAIN)
        

        print("==== Main video widnow Update frame takes {} s ====\n".format(time.perf_counter() - self.cur_time))


    # Fetch the next video frame of the main video window.
    # Several video sources: video file, scene camera video stream, or a simple image with markers to guide gaze
    def get_next_frame(self, data_frame):
        if self.use_scene_cam == True:
            if "scene" in data_frame:
                # if data_frame["scene"] is not None:
                #     scene_cam_frame = data_frame["scene"]["scene_cam_bgr"]
                #     # if it is a string type
                #     if isinstance(scene_cam_frame, str):
                #         scene_cam_frame = None
                # else:
                #     scene_cam_frame = None # No update on scene cam frame.
                scene_cam_frame = self.data_collector.get_scene_cam_buf()
            else:
                scene_cam_frame = self.data_collector.get_scene_cam_frame()
            # Update main video frame if not None
            if scene_cam_frame is not None:
                self.cur_video_frame = scene_cam_frame
        else:
            ret, frame = self.cap.read() # video frame.
            if not ret:
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Restart video if it ends
            else:
                self.cur_video_frame = frame
        
        return self.cur_video_frame


    def circle_on_frame(self, frame, gaze_x, gaze_y, color="r", filled=False):
        if math.isnan(gaze_x) or math.isnan(gaze_y):
            # either put the circule in the center or just don't show it.
            # gaze_x = 0.5
            # gaze_y = 0.5
            return frame

        # Calculate the absolute gaze coordinates on the QLabel
        abs_gaze_x = int(gaze_x * self.width())
        abs_gaze_y = int(gaze_y * self.height())

        label_width = self.video_label.width()
        label_height = self.video_label.height()
        # Check if the gaze is within the video frame boundaries
        if (self.video_label.x() <= abs_gaze_x <= self.video_label.x() + label_width and
                self.video_label.y() <= abs_gaze_y <= self.video_label.y() + label_height):
            
            # Calculate relative gaze coordinates within the video frame
            rel_gaze_x = abs_gaze_x - self.video_label.x()
            rel_gaze_y = abs_gaze_y - self.video_label.y()

            # Draw the gaze marker on the frame
            frame = draw_circle(frame, rel_gaze_x, rel_gaze_y, radius=50, color=color, filled=filled)
            # frame = draw_circle(frame, rel_gaze_x, rel_gaze_y, radius=5, color="b", filled=filled)
            
        return frame

    def closeEvent(self, event):
        self.cap.release()
        # Close all windows
        print("Closing main window and its children.")
        self.analysis_widget.close()
        self.guide_widget.close()
        # super().closeEvent(event)

        

class AnalysisWidget(QMainWindow):
    def __init__(self, fps):
        super().__init__()

        # Set up the user interface
        self.setWindowTitle("Analysis Window")
        self.setGeometry(900, 100, 1200, 1200)
        self.central_widget = QWidget(self)
        self.setCentralWidget(self.central_widget)
        
        self.layout = QGridLayout()
        self.central_widget.setLayout(self.layout)

        self.figures = []
        for i in range(16):
            label = QLabel(self)
            # label_size = (300, 300)
            # label.setFixedSize( *label_size )
            label.resize(300, 300)
            # label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            label.setStyleSheet("border: 1px solid black;")
            self.figures.append(label)
            self.layout.addWidget(label, i//4, i%4)

        self.gaze_label = QLabel("Gaze Location: (0.5, 0.5)")
        self.layout.addWidget(self.gaze_label, 4, 0, 1, 4 ) # row, col, rowspan, colspan
        self.layout.setSpacing(10)  # Adds spacing between grid cells

        self.fps = fps


    def update_figures(self, data_collector):
        # debugpy.breakpoint()

        # TODO: plot updated figs from data_collector
        radar_spectrogram = data_collector.get_radar_spectrogram()
        if radar_spectrogram.shape[-1] == 0:
            return
        # make a figure based on the matrix
        
        for i, label in enumerate(self.figures):
            # Create a dummy data matrix for the spectrogram
            # data_matrix = np.random.random((200, 200))
            data_matrix = radar_spectrogram[i, :, :]

            # print("Data matrix shape: {}, max val {}, min val {}".format(data_matrix.shape, np.max(data_matrix), np.min(data_matrix)))

            # Normalize the data matrix to the range 0-255
            # pdb.set_trace()
            # norm_matrix = cv2.normalize(data_matrix, None, 0, 255, cv2.NORM_MINMAX)
            norm_matrix = (data_matrix - (-60)) / (-10 + 60) * 255  # Scale the data to the range 0-255 from -60 to -5 dB
            # norm_matrix = (data_matrix - np.min(data_matrix)) / (np.max(data_matrix) - np.min(data_matrix)) * 255
            # print("The first 10 values of the data matrix: {}".format(data_matrix[:4, :4]))
            # print("The first 10 values of the normalized matrix: {}".format(norm_matrix[:4, :4]))

            # Convert to uint8
            uint8_matrix = norm_matrix.astype(np.uint8)
            # print("The first 10 values of the uint8 matrix: {}".format(uint8_matrix[:4, :4]))

            # Apply a colormap
            # Note need to reverse the color map to make the high value red, low value blue
            colored_matrix = cv2.applyColorMap(255-uint8_matrix, cv2.COLORMAP_JET)
            # print("The shpae of the colored matrix: {}".format(colored_matrix.shape))
            # print("The first 10 values of the colored matrix: {}".format(colored_matrix[:4, 0, :]))

            # TODO: Figure out what's going on the coloarmap? what color is high?

            # strecth the matrix to make it larger
            tiny_gap = 10 # to avoid a self-expanding bug..
            colored_matrix = cv2.resize(colored_matrix, (colored_matrix.shape[1], label.height()-tiny_gap))

            # Convert to QImage
            h, w, ch = colored_matrix.shape
            bytes_per_line = ch * w
            q_image = QImage(colored_matrix.data, w, h, bytes_per_line, QImage.Format_RGB888)

            label.setPixmap(QPixmap.fromImage(q_image))


    def update_analysis_text(self, text):
        self.gaze_label.setText(text)


import random
# Helper function to generate a random path on a grid, without repeating
def generate_path(X, Y):
    # Initialize grid and visited matrix
    grid = [[(i, j) for j in range(Y)] for i in range(X)]
    visited = [[False]*Y for _ in range(X)]
    path = []
    path_idx = []
    # Random starting point
    start_x, start_y = random.randint(0, X-1), random.randint(0, Y-1)
    stack = [(start_x, start_y)]
    while stack:
        x, y = stack.pop()
        if not visited[x][y]:
            visited[x][y] = True
            path.append((x, y))
            path_idx.append( x* Y + y )
            # Get neighbors and shuffle for randomness
            neighbors = get_neighbors(x, y, X, Y, visited)
            random.shuffle(neighbors)
            stack.extend(neighbors)
    return path_idx
def get_neighbors(x, y, X, Y, visited):
    directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    neighbors = []
    for dx, dy in directions:
        nx, ny = x + dx, y + dy
        if 0 <= nx < X and 0 <= ny < Y and not visited[nx][ny]:
            neighbors.append((nx, ny))
    return neighbors


class GazeGuideWidget(QMainWindow):
    def __init__(self, fps=30, guide_density=1, marker_duration=2, random_mark=False):
        super().__init__()
        # Set up the user interface
        self.setWindowTitle("Video Player that guides users where to look")
        self.setGeometry(100, 100, 1600, 1200)
        self.central_widget = QWidget(self)
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout()
        self.central_widget.setLayout(self.layout)

        # Label to display the video frames
        self.video_label = QLabel(self)
        self.layout.addWidget(self.video_label)

        # Timer to update the video frames
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_frame)
        # Update every X ms
        self.timer.setInterval(round(1000/fps))
        self.timer.start() 

        # Markers to guide user to look at target gaze points.
        self.marker_x, self.marker_y = 0, 0
        self.start_t = time.time()

        # params to control the gaze guide marker density and duration.
        self.guide_density = guide_density
        self.marker_duration = marker_duration

        self.win_mode = videoW_Mode.WAIT_START # wait for user to press keys to start.
        self.random_mark = random_mark
        self.random_refresh_flag = random_mark
    
    def keyPressEvent(self, event):
        # Change the mode of the video window according to the keyboard press.
        if self.win_mode == videoW_Mode.WAIT_START:
            if event.key() == Qt.Key_Space:
                self.win_mode = videoW_Mode.CALI
                self.start_t = time.time()
                print("Start calibration data collection")
            elif event.key() == Qt.Key_Return:
                self.win_mode = videoW_Mode.MAIN
                self.start_t = time.time()
                print("Start main data collection")
        elif self.win_mode == videoW_Mode.CALI_END:
            if event.key() == Qt.Key_Space:
                self.win_mode = videoW_Mode.MAIN
                self.start_t = time.time()
                print("Start main data collection")
        elif self.win_mode == videoW_Mode.PAUSE:
            if event.key() == Qt.Key_Space:
                self.win_mode = videoW_Mode.MAIN
                self.start_t = time.time()
                print("Start main data collection")


    def update_frame(self):
        # ==== Get the next frame from video file. ====
        frame = self.get_next_frame()
        if frame is None:
            print("No frame from video file.")
            return
        
        # Get the size of the QLabel
        label_width = self.video_label.width()
        label_height = self.video_label.height()

        # Resize the frame to fit the QLabel
        frame = cv2.resize(frame, (label_width, label_height))
        # print("Resize video frame takes {} s".format(time.perf_counter() - v_frame_handling_s_t))

        # Draw gaze guiding markers
        frame = self.update_guide_marker(frame)
        
        if self.win_mode == videoW_Mode.WAIT_START:
            draw_text_center(frame, "Waiting... Press SPACE to start clibration data collection, Press ENTER to start main data collection")
        elif self.win_mode == videoW_Mode.CALI_END:
            draw_text_center(frame, "Press SPACE to continue start main data collection")
        elif self.win_mode == videoW_Mode.PAUSE:
            draw_text_center(frame, "PAUSE.. Change face orientation and start next round by pressing SPACE.")
        
        
        set_video_Pixmap(self.video_label, frame)

    def update_guide_marker(self, frame):
        disp_x_lim = [0.03, 0.97]
        disp_y_lim = [0.05, 0.95]

        # According to mode, update the gaze guide marker position or not.
        if self.win_mode == videoW_Mode.WAIT_START or self.win_mode == videoW_Mode.CALI_END or self.win_mode == videoW_Mode.PAUSE:
            return frame
        elif self.win_mode == videoW_Mode.MAIN:
            # update the gaze guide marker position accoding to the time
            time_passed = time.time() - self.start_t

            time_per_grid = self.marker_duration
            # Assuming a 16:10 display
            grid_num_x = round(6 * self.guide_density) + 1
            grid_num_y = round(4 * self.guide_density) + 1

            # index of the current grid cell, looped around the grid.
            grid_index = int( (time_passed // time_per_grid) % (grid_num_x * grid_num_y))

            if grid_index == 0 and self.random_mark == True and self.random_refresh_flag == True:
                # generate a random index list by shuffling [0 ... grid_num_x * grid_num_y - 1]
                self.random_index_list = generate_path(grid_num_x, grid_num_y) # generate a random walk path on a grid, without repeating
                self.random_refresh_flag = False
            elif grid_index == 0 and self.random_mark == False:
                self.random_index_list = np.arange(grid_num_x * grid_num_y)
            
            # reset refresh flag after the first index to avoid refreshing multiple times.
            if grid_index == 1 and self.random_mark == True:
                self.random_refresh_flag = True
            

            if grid_index == 0 and time_passed > time_per_grid:
                self.win_mode = videoW_Mode.PAUSE
                print("Pause data collection, change face orientation and start next round by pressing SPACE.")
                return frame

            # X and Y coordinates accoridng to the grid index, [0, 1.0]
            self.marker_x = (self.random_index_list[grid_index] % grid_num_x ) / (grid_num_x-1) 
            self.marker_y = (self.random_index_list[grid_index] // grid_num_x ) / (grid_num_y-1)

            # scale marker_x, marker_y to the display size
            x_lim = disp_x_lim
            y_lim = disp_y_lim
            self.marker_x = x_lim[0] + (x_lim[1] - x_lim[0]) * self.marker_x
            self.marker_y = y_lim[0] + (y_lim[1] - y_lim[0]) * self.marker_y

        elif self.win_mode == videoW_Mode.CALI:
            # update the gaze guide marker position accoding to the time
            time_passed = time.time() - self.start_t
            time_per_grid = 1.7

            # Center points first, then 4 corners, then 4 edges
            cali_marker_locs = [[0.5, 0.5],\
                                [disp_x_lim[0], disp_y_lim[0]], [disp_x_lim[1], disp_y_lim[0]], \
                                [disp_x_lim[0], disp_y_lim[1]], [disp_x_lim[1], disp_y_lim[1]], \
                                [0.5, disp_y_lim[0]], [disp_x_lim[0], 0.5], [disp_x_lim[1], 0.5], [0.5, disp_y_lim[1]]]

            # index of the current grid cell, looped around the grid.
            grid_index = int( (time_passed // time_per_grid) % len(cali_marker_locs) )

            # X and Y coordinates accoridng to the grid index, [0, 1.0]
            self.marker_x = cali_marker_locs[grid_index][0]
            self.marker_y = cali_marker_locs[grid_index][1]

            if time_passed > 15.3:
                self.win_mode = videoW_Mode.CALI_END
                self.start_t = time.time()
                print("End calibration data collection")

        # print("marker_x: {}, marker_y: {}".format(self.marker_x, self.marker_y))
            
        # Draw guiding marker on the frame and return.
        frame = self.circle_on_frame(frame, self.marker_x, self.marker_y, "g", filled=True)
        frame = self.circle_on_frame(frame, self.marker_x, self.marker_y, "b", filled=True, radius=5)
        return frame

    # Fetch the next video frame of the main video window.
    # Several video sources: video file, scene camera video stream, or a simple image with markers to guide gaze
    def get_next_frame(self):
        # if self has no attribute "tmp_video_frame", load a cv2 frame from a jpg file
        if not hasattr(self, "tmp_video_frame"):
            self.tmp_video_frame = cv2.imread("./yosemite.jpg") # load a frame from the jpg file.
        
        return self.tmp_video_frame


    def circle_on_frame(self, frame, gaze_x, gaze_y, color="g", filled=False, radius=80):
        if math.isnan(gaze_x) or math.isnan(gaze_y):
            # either put the circule in the center or just don't show it.
            # gaze_x = 0.5
            # gaze_y = 0.5
            return frame

        # Calculate the absolute gaze coordinates on the QLabel
        abs_gaze_x = int(gaze_x * self.width())
        abs_gaze_y = int(gaze_y * self.height())

        label_width = self.video_label.width()
        label_height = self.video_label.height()
        # Check if the gaze is within the video frame boundaries
        if (self.video_label.x() <= abs_gaze_x <= self.video_label.x() + label_width and
                self.video_label.y() <= abs_gaze_y <= self.video_label.y() + label_height):
            
            # Calculate relative gaze coordinates within the video frame
            rel_gaze_x = abs_gaze_x - self.video_label.x()
            rel_gaze_y = abs_gaze_y - self.video_label.y()

            # Draw the gaze marker on the frame
            frame = draw_circle(
                                frame, rel_gaze_x, rel_gaze_y, 
                                radius= round(radius / self.guide_density), # larger marker for lower density.
                                color=color, filled=filled # filled circle 
                                )
            
        return frame


# Note: The FPS for QT windows should be higher than data frame fps. QT timer has some issue with constant time interval...
def start_GUI_loop(data_collector, fps=30, load_model_path=None, et_model_in=None, guide_density=1, marker_duration=1, random_mark=False):
    # Create the application instance
    app = QApplication(sys.argv)


    # load NN model for inference
    et_model = None
    if load_model_path is not None:
        print("Loading model from {}".format(load_model_path))
        try:
            et_model = load_ET_model(load_model_path)
            et_model.type = "radar"
        except:
            print("Failed to load model, try image model loading from {}".format(load_model_path))
            et_model = load_ET_image_model(load_model_path)
            et_model.type = "eye"
    
    if et_model_in is not None:
        et_model = et_model_in

    # Create and show the video widget
    qt_fps = fps + 20 # QT timer has some issue with constant time interval...
    video_widget = VideoWidget(data_collector, qt_fps, et_model=et_model, scene_cam=True, guide_density=guide_density, marker_duration=marker_duration, random_mark=random_mark)
    video_widget.show()

    # manual update for debugging
    # video_widget.update_frame()

    # Run the application's main loop
    app.exec_()

    # stop data collector when the GUI is closed
    data_collector.stop_worker()

if __name__ == "__main__":
    # from EyeTracker_tobii_fusion import EyeTrackerTobiiFusion
    # from Radar_TR24 import Radar

    import torch
    torch.set_default_device("cuda")

    # Create the application instance
    # start_GUI_loop(DataCollector(data_filename=None), fps=30, load_model_path=None)
    # start_GUI_loop(DataCollector(data_filename=None), fps=30, load_model_path="./models/selected/model_vec_0614_newfiles_noPretrainW.ckpt")
    # start_GUI_loop(DataCollector(data_filename=None), fps=30, load_model_path="./models/best_ckpt/model_vec_0621_moreData_bf-v1.ckpt")
    # start_GUI_loop(DataCollector(data_filename=None), fps=30, load_model_path="./models/selected/model_vec_0624_moreData_bf-linear.ckpt")
    # start_GUI_loop(DataCollector(data_filename=None), fps=30, load_model_path="./models/selected/model_vec_0627_eye-best.ckpt")

    # Update the load_model_path to load the model you want to RUN DEMO.
    start_GUI_loop(
        DataCollector(data_filename=None), 
        fps=30, 
        load_model_path="./models/best_ckpt/model_pl_disp_0820_${PC_USER}_40sets-v2.ckpt",
        guide_density=0.5,
        random_mark=True
        )
