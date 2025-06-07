import sys
import os
import threading
import warnings
from collections import defaultdict
import platform

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QFileDialog, QProgressBar, QMessageBox,
    QComboBox, QTextEdit, QSlider, QFrame
)
from PyQt5.QtCore import Qt, pyqtSignal, QObject, QUrl, QMetaObject, QThread
from PyQt5.QtGui import QIcon

import supervision as sv
import numpy as np
import cv2  # Import OpenCV for image writing
import vlc  # Import VLC for video playback

# Import your existing modules
from model import player, field
from team_preprocessor import extract_crops
from team_classifier import TeamClassifier
from Persepctive_Transformer import ViewTransformer
from PitchConfig import SoccerPitchConfiguration
from player_motion_estimator import GaitMetricsEstimator
from Goalkeeper_resolver import resolve_goalkeepers_team_id
from utility import get_center_of_boxes, frames_to_video_generator
from visual_aid import Tracker_Id_Manager, plot_stride_rate_fluctuations
from overlay_estimator import create_stats_overlay, radar_pitch_overlay

# Suppress warnings and set environment variables
warnings.filterwarnings("ignore")
os.environ["ONNXRUNTIME_EXECUTION_PROVIDERS"] = "[CUDAExecutionProvider]"
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'


class ProcessingThread(QThread):
    progress_signal = pyqtSignal(int)
    finished_signal = pyqtSignal()
    log_signal = pyqtSignal(str)

    def __init__(self, source_video_path, output_video_path, output_visualization_path, device, parent=None):
        super().__init__(parent)
        self.source_video_path = source_video_path
        self.output_video_path = output_video_path
        self.output_visualization_path = output_visualization_path
        self.device = device
        self.is_paused = False
        self.is_stopped = False

    def run(self):
        try:
            # Configuration/Settings
            SOURCE_VIDEO_PATH = self.source_video_path
            OUTPUT_VIDEO = self.output_video_path
            OUTPUT_VIDEO_VISUALIZATION = self.output_visualization_path
            IMAGE_FOLDER = 'frames'
            PLAYER_DETECTION_MODEL = player()
            FIELD_DETECTION_MODEL = field()
            BALL_ID = 0
            GOALKEEPER_ID = 1
            PLAYER_ID = 2
            REFEREE_ID = 3
            DEVICE = self.device
            STRIDE = 30
            CONFIG = SoccerPitchConfiguration()
            TRACKER_ID_MANAGER = Tracker_Id_Manager()
            video_info = sv.VideoInfo.from_video_path(SOURCE_VIDEO_PATH)
            fps = video_info.fps
            ESTIMATOR = GaitMetricsEstimator(frame_rate=fps)

            # Ensure the frames directory exists
            if not os.path.exists(IMAGE_FOLDER):
                os.makedirs(IMAGE_FOLDER)

            # Clear existing frames
            for file in os.listdir(IMAGE_FOLDER):
                os.remove(os.path.join(IMAGE_FOLDER, file))

            # Classifier fitting for team assignment
            self.log_signal.emit('Extracting player crops for team classification...')
            crops = extract_crops(SOURCE_VIDEO_PATH, PLAYER_DETECTION_MODEL=PLAYER_DETECTION_MODEL, PLAYER_ID=PLAYER_ID, STRIDE=STRIDE)
            team_classifier = TeamClassifier(device=DEVICE)
            team_classifier.fit(crops)
            self.log_signal.emit('Team classifier trained.')

            # Prepare annotators
            ellipse_annotator = sv.EllipseAnnotator(
                color=sv.ColorPalette.from_hex(['#00BFFF', '#FF1493', '#FFD700']),
                thickness=2
            )
            label_annotator = sv.LabelAnnotator(
                color=sv.ColorPalette.from_hex(['#00BFFF', '#FF1493', '#FFD700']),
                text_color=sv.Color.from_hex('#000000'),
                text_position=sv.Position.BOTTOM_CENTER
            )

            # Tracker Initialization
            tracker = sv.ByteTrack()
            tracker.reset()

            # Frame generator and video sink initialization
            frame_generator = sv.get_video_frames_generator(SOURCE_VIDEO_PATH)
            video_info = sv.VideoInfo.from_video_path(SOURCE_VIDEO_PATH)
            video_sink = sv.VideoSink(OUTPUT_VIDEO, video_info)

            # Tracks structure
            tracks = {
                'players': defaultdict(lambda: defaultdict(dict)),
                'goalkeepers': defaultdict(lambda: defaultdict(dict)),
                'referee': defaultdict(lambda: defaultdict(dict))
            }

            all_players_data = defaultdict(list)
            total_frames = video_info.total_frames

            self.log_signal.emit('Processing frames...')
            with video_sink:
                for frame_num, frame in enumerate(frame_generator):
                    if self.is_stopped:
                        self.log_signal.emit('Processing stopped by user.')
                        break
                    while self.is_paused:
                        QApplication.processEvents()
                        self.msleep(100)
                        continue  # Wait if paused

                    # Detect players
                    result = PLAYER_DETECTION_MODEL.infer(frame, confidence=0.3)[0]
                    detections = sv.Detections.from_inference(result)

                    # Ball detections processing
                    ball_detections = detections[detections.class_id == BALL_ID]
                    ball_detections.xyxy = sv.pad_boxes(xyxy=ball_detections.xyxy, px=10)

                    # Other detections processing
                    all_detections = detections[detections.class_id != BALL_ID]
                    all_detections = all_detections.with_nms(threshold=0.5, class_agnostic=True)
                    all_detections = tracker.update_with_detections(detections=all_detections)

                    # Separate detections by class
                    goalkeepers_detections = all_detections[all_detections.class_id == GOALKEEPER_ID]
                    players_detections = all_detections[all_detections.class_id == PLAYER_ID]
                    referees_detections = all_detections[all_detections.class_id == REFEREE_ID]

                    # Team assignment logic for players
                    players_crops = [sv.crop_image(frame, xyxy) for xyxy in players_detections.xyxy]
                    players_detections.class_id = team_classifier.predict(players_crops)

                    goalkeepers_detections.class_id = resolve_goalkeepers_team_id(
                        players_detections, goalkeepers_detections)

                    referees_detections.class_id -= 1

                    all_detections = sv.Detections.merge([players_detections, goalkeepers_detections, referees_detections])
                    all_detections.class_id = all_detections.class_id.astype(int)

                    TRACKER_ID_MANAGER.update_mapping(all_detections.tracker_id)
                    annotated_frame = ellipse_annotator.annotate(scene=frame, detections=all_detections)

                    # Annotate frame with labels
                    labels = [
                        f"#{tracker_id}"
                        for tracker_id in all_detections.tracker_id
                    ]
                    annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=all_detections, labels=labels)

                    # Update tracks with consistent tracking
                    for class_id, tracker_id, bbox in zip(all_detections.class_id, all_detections.tracker_id, all_detections.xyxy):
                        if class_id == REFEREE_ID:
                            continue

                        center_of_boxes = get_center_of_boxes(bbox)
                        # Use tracker_id as the key to ensure consistent tracking
                        tracks['players'][frame_num][tracker_id] = {
                            'position_transformed': center_of_boxes,
                            'class_id': class_id  # Store class_id for team identification
                        }

                    # Call gait metrics estimator
                    ESTIMATOR.add_metrics(tracks=tracks)

                    # Prepare player stats for overlay with robust metric retrieval
                    player_stats = {}
                    for tracker_id in tracks['players'][frame_num].keys():
                        # Safely access metrics across all frames for this tracker_id
                        stride_rates = [
                            frame_tracks[tracker_id].get('metrics', {}).get('stride_rate', 0.0)
                            for frame_num, frame_tracks in tracks['players'].items()
                            if tracker_id in frame_tracks and 'metrics' in frame_tracks[tracker_id]
                        ]

                        speeds = [
                            frame_tracks[tracker_id].get('metrics', {}).get('speed_kmph', 0.0)
                            for frame_num, frame_tracks in tracks['players'].items()
                            if tracker_id in frame_tracks and 'metrics' in frame_tracks[tracker_id]
                        ]

                        # Use average stride rate if available
                        avg_stride_rate = sum(stride_rates) / len(stride_rates) if stride_rates else 0.0
                        avg_speed_kmph = sum(speeds) / len(speeds) if speeds else 1
                        player_stats[tracker_id] = {
                            'avg_stride_rate': avg_stride_rate
                        }

                    for tracker_id, stats in player_stats.items():
                        all_players_data[tracker_id].append({
                            "frame": frame_num,
                            "stride_rate": stats['avg_stride_rate'],
                            "tracker_id": tracker_id
                        })

                    # Add stats overlay to the frame
                    annotated_frame = create_stats_overlay(annotated_frame, player_stats)

                    # Field detection and perspective transformation
                    result = FIELD_DETECTION_MODEL.infer(frame, confidence=0.3)[0]
                    key_points = sv.KeyPoints.from_inference(result)

                    # Apply perspective transformation and draw radar
                    filter = key_points.confidence[0] > 0.5
                    frame_reference_points = key_points.xy[0][filter]
                    pitch_reference_points = np.array(CONFIG.vertices)[filter]

                    transformer = ViewTransformer(
                        source=frame_reference_points,
                        target=pitch_reference_points
                    )

                    frame_ball_xy = ball_detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                    pitch_ball_xy = transformer.transform_points(points=frame_ball_xy)

                    players_xy = players_detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                    pitch_players_xy = transformer.transform_points(points=players_xy)

                    referees_xy = referees_detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                    pitch_referees_xy = transformer.transform_points(points=referees_xy)

                    # Radar pitch generation and overlay
                    annotated_frame = radar_pitch_overlay(
                        pitch_ball_xy=pitch_ball_xy,
                        PLAYER_DETECTION=players_detections,
                        pitch_players_xy=pitch_players_xy,
                        pitch_refrees_xy=pitch_referees_xy,
                        CONFIG=CONFIG,
                        FRAME=frame,
                        ANNOTATED_FRAME=annotated_frame
                    )

                    # Plot stride rate fluctuations (if needed)
                    plot_stride_rate_fluctuations(
                        all_players_data=all_players_data,
                        frame_num=frame_num,
                        active_ids=TRACKER_ID_MANAGER.get_active_ids()
                    )

                    # Write frame to video sink
                    video_sink.write_frame(annotated_frame)

                    # Save frames for visualization video
                    frame_filename = os.path.join(IMAGE_FOLDER, f'frame_{frame_num:06d}.jpg')
                    cv2.imwrite(frame_filename, annotated_frame)  # Use cv2.imwrite

                    # Update progress
                    progress_percent = int((frame_num / total_frames) * 100)
                    self.progress_signal.emit(progress_percent)

                    # Process events to keep GUI responsive
                    QApplication.processEvents()

                    # Log every 10% progress
                    if frame_num % max(int(total_frames / 10), 1) == 0:
                        self.log_signal.emit(f'Processing {progress_percent}% complete.')

                self.log_signal.emit('Processing completed.')
                self.finished_signal.emit()

            # Generate visualization video
            frames_to_video_generator(
                image_folder=IMAGE_FOLDER,
                fps=fps,
                output_video_path=OUTPUT_VIDEO_VISUALIZATION
            )

        except Exception as e:
            self.log_signal.emit(f'Error: {str(e)}')
            self.finished_signal.emit()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Soccer Analytics Processor')
        self.setGeometry(100, 100, 1200, 800)
        # self.setWindowIcon(QIcon('icon.png'))  # Uncomment and set your own icon file

        self.source_video_path = ''
        self.output_video_path = ''
        self.output_visualization_path = ''
        self.device = 'cuda'  # Default device

        # Initialize the VLC media players
        self.os_name = platform.system()
        self.vlc_instance = vlc.Instance()

        self.vlc_player_output = self.vlc_instance.media_player_new()
        self.vlc_player_visualization = self.vlc_instance.media_player_new()

        self.initUI()

        self.processing_thread = None

    def initUI(self):
        # Video frames for displaying output videos
        self.video_frame_output = QFrame()
        self.video_frame_visualization = QFrame()

        # Labels for the videos
        output_label = QLabel('Output Video')
        visualization_label = QLabel('Visualization Video')

        # Video layouts
        video_layout = QHBoxLayout()
        video_layout.addWidget(self.video_frame_output)
        video_layout.addWidget(self.video_frame_visualization)

        label_layout = QHBoxLayout()
        label_layout.addWidget(output_label)
        label_layout.addWidget(visualization_label)

        # Playback controls
        self.play_button = QPushButton('Play')
        self.pause_button = QPushButton('Pause')
        self.stop_button = QPushButton('Stop')

        self.play_button.setEnabled(False)
        self.pause_button.setEnabled(False)
        self.stop_button.setEnabled(False)

        # Slider for video position
        self.position_slider = QSlider(Qt.Horizontal)
        self.position_slider.setRange(0, 1000)

        # Widgets
        self.select_button = QPushButton('Select Video')
        self.process_button = QPushButton('Start Processing')

        self.device_label = QLabel('Select Device:')
        self.device_combo = QComboBox()
        self.device_combo.addItems(['cuda', 'cpu'])
        self.device_combo.currentTextChanged.connect(self.device_changed)

        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)

        # Layouts
        control_layout = QHBoxLayout()
        control_layout.addWidget(self.play_button)
        control_layout.addWidget(self.pause_button)
        control_layout.addWidget(self.stop_button)
        control_layout.addWidget(self.position_slider)

        top_layout = QHBoxLayout()
        top_layout.addWidget(self.select_button)
        top_layout.addWidget(self.process_button)
        top_layout.addWidget(self.device_label)
        top_layout.addWidget(self.device_combo)

        main_layout = QVBoxLayout()
        main_layout.addLayout(video_layout)
        main_layout.addLayout(label_layout)
        main_layout.addLayout(control_layout)
        main_layout.addLayout(top_layout)
        main_layout.addWidget(self.progress_bar)
        main_layout.addWidget(self.log_text)

        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

        # Connections
        self.select_button.clicked.connect(self.select_video)
        self.process_button.clicked.connect(self.start_processing)
        self.play_button.clicked.connect(self.play_videos)
        self.pause_button.clicked.connect(self.pause_videos)
        self.stop_button.clicked.connect(self.stop_videos)
        self.position_slider.sliderMoved.connect(self.set_position)

        # Assign VLC video outputs to the frames
        if self.os_name == "Windows":
            self.vlc_player_output.set_hwnd(self.video_frame_output.winId())
            self.vlc_player_visualization.set_hwnd(self.video_frame_visualization.winId())
        elif self.os_name == "Linux":
            self.vlc_player_output.set_xwindow(self.video_frame_output.winId())
            self.vlc_player_visualization.set_xwindow(self.video_frame_visualization.winId())
        elif self.os_name == "Darwin":
            self.vlc_player_output.set_nsobject(int(self.video_frame_output.winId()))
            self.vlc_player_visualization.set_nsobject(int(self.video_frame_visualization.winId()))

        # VLC player events
        self.vlc_player_output.event_manager().event_attach(
            vlc.EventType.MediaPlayerTimeChanged, self.update_position)
        self.vlc_player_output.event_manager().event_attach(
            vlc.EventType.MediaPlayerLengthChanged, self.update_duration)

    def device_changed(self, text):
        self.device = text
        self.log(f'Device changed to {self.device}')

    def select_video(self):
        options = QFileDialog.Options()
        options |= QFileDialog.ReadOnly
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Video File",
            "",
            "Video Files (*.mp4 *.avi);;All Files (*)",
            options=options
        )
        if file_path:
            self.source_video_path = file_path
            output_dir = os.path.dirname(file_path)
            output_filename = os.path.splitext(os.path.basename(file_path))[0] + '_output.mp4'
            visualization_filename = os.path.splitext(os.path.basename(file_path))[0] + '_visualization.mp4'
            self.output_video_path = os.path.join(output_dir, output_filename)
            self.output_visualization_path = os.path.join(output_dir, visualization_filename)
            self.log(f'Selected video: {file_path}')
        else:
            self.log('No video selected.')

    def start_processing(self):
        if not self.source_video_path:
            QMessageBox.warning(self, 'Warning', 'Please select a video file first.')
            return

        self.processing_thread = ProcessingThread(
            source_video_path=self.source_video_path,
            output_video_path=self.output_video_path,
            output_visualization_path=self.output_visualization_path,
            device=self.device
        )
        self.processing_thread.progress_signal.connect(self.update_progress)
        self.processing_thread.finished_signal.connect(self.processing_finished)
        self.processing_thread.log_signal.connect(self.log)

        self.processing_thread.start()

        self.log('Processing started.')
        self.process_button.setEnabled(False)
        self.play_button.setEnabled(False)
        self.pause_button.setEnabled(False)
        self.stop_button.setEnabled(False)

    def play_videos(self):
        if os.path.exists(self.output_video_path) and os.path.exists(self.output_visualization_path):
            # Load media content
            media_output = self.vlc_instance.media_new(self.output_video_path)
            media_visualization = self.vlc_instance.media_new(self.output_visualization_path)

            self.vlc_player_output.set_media(media_output)
            self.vlc_player_visualization.set_media(media_visualization)

            # Play both videos
            self.vlc_player_output.play()
            self.vlc_player_visualization.play()

            self.log('Playing output videos.')
        else:
            QMessageBox.warning(self, 'Warning', 'Output video files not found.')
            self.log('Output video files not found.')

    def pause_videos(self):
        # Pause both videos
        self.vlc_player_output.pause()
        self.vlc_player_visualization.pause()
        self.log('Videos paused.')

    def stop_videos(self):
        # Stop both videos
        self.vlc_player_output.stop()
        self.vlc_player_visualization.stop()
        self.log('Videos stopped.')

    def update_position(self, event):
        position = self.vlc_player_output.get_time()
        duration = self.vlc_player_output.get_length()

        if duration > 0:
            slider_position = int(position * 1000 / duration)
            self.position_slider.setValue(slider_position)

    def update_duration(self, event):
        duration = self.vlc_player_output.get_length()
        if duration > 0:
            self.position_slider.setRange(0, 1000)

    def set_position(self, position):
        duration = self.vlc_player_output.get_length()
        if duration > 0:
            new_time = int(position * duration / 1000)
            self.vlc_player_output.set_time(new_time)
            self.vlc_player_visualization.set_time(new_time)

    def update_progress(self, value):
        self.progress_bar.setValue(value)

    def processing_finished(self):
        self.progress_bar.setValue(100)
        self.log('Processing thread finished.')
        QMessageBox.information(self, 'Info', 'Processing completed.')

        # Enable the Play button
        self.play_button.setEnabled(True)
        self.pause_button.setEnabled(True)
        self.stop_button.setEnabled(True)
        self.process_button.setEnabled(True)

    def log(self, message):
        self.log_text.append(message)
        self.log_text.ensureCursorVisible()


def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
