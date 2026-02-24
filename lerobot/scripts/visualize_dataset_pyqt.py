import sys
import cv2
from PyQt5.QtWidgets import (
    QApplication, QWidget, QHBoxLayout, QVBoxLayout, QListWidget, QLabel, QPushButton, QSlider
)
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QImage, QPixmap
import os

class DualVideoPlayer(QWidget):
    def __init__(self, videos_info, episodes):
        super().__init__()
        self.videos_info = videos_info
        self.episodes = episodes
        self.current_episode = 0
        self.caps = [None, None]
        self.timer = QTimer()
        self.timer.timeout.connect(self.next_frame)
        self.frame_count = 0
        self.slider = None
        self.slider_updating = False
        self.init_ui()

    def init_ui(self):
        layout = QHBoxLayout(self)

        self.episode_list = QListWidget()
        for ep in self.episodes:
            self.episode_list.addItem(f"Episode {ep}")

        # Define self.labels before connecting signals
        self.labels = [QLabel("Video 1"), QLabel("Video 2")]

        # Right: Video and info
        right_layout = QVBoxLayout()

        # Video display
        video_layout = QHBoxLayout()
        for label in self.labels:
            label.setAlignment(Qt.AlignCenter)
            label.setCursor(Qt.ArrowCursor)  # Ensure the cursor is visible
            video_layout.addWidget(label, 1)
        right_layout.addLayout(video_layout, 10)

        # Info label
        self.info_label = QLabel("")
        right_layout.addWidget(self.info_label, 1)

        # Slider for progress
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(0)
        self.slider.setMaximum(100)
        self.slider.sliderPressed.connect(self.slider_pressed)
        self.slider.sliderReleased.connect(self.slider_released)
        self.slider.valueChanged.connect(self.slider_moved)
        right_layout.addWidget(self.slider, 1)

        # Play button (optional, can be removed if you want)
        self.play_btn = QPushButton("Play")
        self.play_btn.clicked.connect(self.play_video)
        right_layout.addWidget(self.play_btn, 1)

        layout.addWidget(self.episode_list, 1)
        layout.addLayout(right_layout, 4)
        self.setLayout(layout)
        self.setWindowTitle("LeRobot Dual Video Visualization")

        # Now connect the signal and set the current row
        self.episode_list.currentRowChanged.connect(self.load_episode)
        self.episode_list.setCurrentRow(0)  # This will trigger load_episode and auto-play

    def load_episode(self, idx):
        self.current_episode = idx
        self.stop_video()
        for label in self.labels:
            label.setText("Loading...")
        self.info_label.setText("")
        self.caps = [None, None]
        self.play_video()  # Automatically start video when episode is selected

    def play_video(self):
        self.stop_video()
        video_info = self.videos_info[self.current_episode]
        urls = [video_info["url"], video_info.get("url2")]
        language_instruction = video_info.get("language_instruction", "")
        if isinstance(language_instruction, list):
            language_instruction = " | ".join(str(x) for x in language_instruction)
        self.info_label.setText(f"Episode {self.episodes[self.current_episode]}: {language_instruction}")

        if not os.path.exists(urls[0]) or not os.path.exists(urls[1]):
            for i, url in enumerate(urls):
                if not os.path.exists(url):
                    self.labels[i].setText(f"File not found: {url}")
            return

        # Open both videos
        self.caps = [cv2.VideoCapture(urls[0]), cv2.VideoCapture(urls[1])]
        if not self.caps[0].isOpened() or not self.caps[1].isOpened():
            for i, cap in enumerate(self.caps):
                if not cap.isOpened():
                    self.labels[i].setText(f"Cannot open video: {urls[i]}")
            return

        # Use the shortest video for frame count
        frame_counts = [int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for cap in self.caps]
        self.frame_count = min(frame_counts)
        self.slider.setMaximum(self.frame_count - 1)
        self.slider.setValue(0)
        self.timer.start(30)

    def next_frame(self):
        if any(cap is None for cap in self.caps):
            return
        frames = []
        for cap in self.caps:
            ret, frame = cap.read()
            if not ret:
                self.stop_video()
                return
            frames.append(frame)

        # Overlay text
        video_info = self.videos_info[self.current_episode]
        language_instruction = video_info.get("language_instruction", "")
        if isinstance(language_instruction, list):
            language_instruction = " | ".join(str(x) for x in language_instruction)
        overlay_text = f"Episode {self.episodes[self.current_episode]}: {language_instruction}"
        for i, frame in enumerate(frames):
            cv2.putText(
                frame, overlay_text, (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA
            )
            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            qt_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            self.labels[i].setPixmap(QPixmap.fromImage(qt_img))

        # Update slider position
        if not self.slider_updating:
            pos = int(self.caps[0].get(cv2.CAP_PROP_POS_FRAMES))
            self.slider.blockSignals(True)
            self.slider.setValue(pos)
            self.slider.blockSignals(False)

    def slider_pressed(self):
        self.slider_updating = True

    def slider_released(self):
        self.slider_updating = False
        self.seek_videos(self.slider.value())

    def slider_moved(self, value):
        if self.slider_updating:
            self.seek_videos(value)

    def seek_videos(self, frame_idx):
        for cap in self.caps:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

    def stop_video(self):
        self.timer.stop()
        for cap in self.caps:
            if cap is not None:
                cap.release()
        self.caps = [None, None]

    def closeEvent(self, event):
        self.stop_video()
        event.accept()

# Example usage:
if __name__ == "__main__":
    os.environ["QT_LOGGING_RULES"] = "*.debug=false;qt.qpa.*=false"
    os.environ["QT_DEBUG_PLUGINS"] = "0"
    # Example data: url2 is the second video for the same episode
    videos_info = [
        {
            'url': '.cache/huggingface/lerobot/data_collection/grasp_2_cam_2/videos/chunk-000/observation.images.arm/episode_000000.mp4',
            'url2': '.cache/huggingface/lerobot/data_collection/grasp_2_cam_2/videos/chunk-000/observation.images.front/episode_000000.mp4',
            'filename': 'observation.images.arm',
            'language_instruction': ['Grasp a pink block up then put it into box.']
        },
        {
            'url': '.cache/huggingface/lerobot/data_collection/grasp_2_cam_2/videos/chunk-000/observation.images.arm/episode_000001.mp4',
            'url2': '.cache/huggingface/lerobot/data_collection/grasp_2_cam_2/videos/chunk-000/observation.images.front/episode_000001.mp4',
            'filename': 'observation.images.front',
            'language_instruction': ['Move the blue block to the left.']
        }
    ]

    # In your __main__ block, before passing to DualVideoPlayer:
    for v in videos_info:
        v['url'] = os.path.abspath(v['url'])
        if 'url2' in v and v['url2']:
            v['url2'] = os.path.abspath(v['url2'])

    episodes = [0, 1]

    app = QApplication(sys.argv)
    player = DualVideoPlayer(videos_info, episodes)
    player.resize(1200, 600)
    player.show()
    sys.exit(app.exec_())