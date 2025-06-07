"""
Soccer Analytics API: Multithreaded Processing & React Integration
"""
import supervision as sv
import numpy as np
import os
import time
import json
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import queue
import threading
from fastapi import FastAPI, File, UploadFile, WebSocket, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, StreamingResponse
import uvicorn
from typing import Dict, List, Optional, Union
from pydantic import BaseModel
import uuid
import logging
from collections import defaultdict
from pathlib import Path
import warnings
import asyncio
import io
import cv2

# Local imports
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

# Setup logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger("soccer_analytics")

# Suppress warnings
warnings.filterwarnings("ignore")
os.environ["ONNXRUNTIME_EXECUTION_PROVIDERS"] = "[CUDAExecutionProvider]"
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# Constants
BALL_ID = 0
GOALKEEPER_ID = 1
PLAYER_ID = 2
REFEREE_ID = 3
DEVICE = 'cuda'
STRIDE = 30
DEFAULT_CONFIDENCE = 0.3
NMS_THRESHOLD = 0.5
TEMP_DIR = Path("temp")
FRAME_DIR = Path("frames")
OUTPUT_DIR = Path("output_videos")

# Ensure directories exist
for directory in [TEMP_DIR, FRAME_DIR, OUTPUT_DIR]:
    directory.mkdir(exist_ok=True, parents=True)

# Data models for API
class ProcessingStatus(BaseModel):
    job_id: str
    status: str
    progress: float
    message: Optional[str] = None

class ProcessingResult(BaseModel):
    job_id: str
    video_url: str
    visualization_url: str
    metrics: Dict

class VideoAnalysisRequest(BaseModel):
    video_path: str
    output_name: Optional[str] = None
    confidence: float = DEFAULT_CONFIDENCE
    stride: int = STRIDE

# Global job store
active_jobs = {}

# FastAPI app
app = FastAPI(title="Soccer Analytics API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Specify frontend domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class FrameProcessor:
    """
    Handles the soccer video frame processing with multithreading
    """
    def __init__(self, video_path, output_path, vis_output_path, confidence=0.3, stride=30, device='cuda'):
        self.video_path = video_path
        self.output_path = output_path
        self.vis_output_path = vis_output_path
        self.confidence = confidence
        self.stride = stride
        self.device = device
        self.config = SoccerPitchConfiguration()
        
        # Initialize models
        self.player_model = player()
        self.field_model = field()
        self.tracker = sv.ByteTrack()
        self.tracker_id_manager = Tracker_Id_Manager()
        
        # Get video info
        self.video_info = sv.VideoInfo.from_video_path(video_path)
        self.fps = self.video_info.fps
        self.total_frames = self.video_info.total_frames
        
        # Initialize estimator
        self.estimator = GaitMetricsEstimator(frame_rate=self.fps)
        
        # Initialize team classifier
        self.team_classifier = None  # Will be initialized during processing
        
        # Data structures
        self.tracks = {
            'players': defaultdict(lambda: defaultdict(dict)),
            'goalkeepers': defaultdict(lambda: defaultdict(dict)),
            'referee': defaultdict(lambda: defaultdict(dict))
        }
        self.all_players_data = defaultdict(list)
        
        # Queues for thread communication
        self.frame_queue = queue.Queue(maxsize=50)  # Raw frames
        self.detection_queue = queue.Queue(maxsize=50)  # Detection results
        self.tracking_queue = queue.Queue(maxsize=50)  # Tracking results
        self.metrics_queue = queue.Queue(maxsize=50)  # Metrics results
        self.rendering_queue = queue.Queue(maxsize=50)  # Frames for rendering
        
        # Threading control
        self.stop_event = threading.Event()
        self.progress = 0
        self.frame_lock = threading.Lock()
        
        # Annotators
        self.ellipse_annotator = sv.EllipseAnnotator(
            color=sv.ColorPalette.from_hex(['#00BFFF', '#FF1493', '#FFD700']),
            thickness=2
        )
        self.triangle_annotator = sv.TriangleAnnotator(
            color=sv.Color.from_hex('#FFD700'),
            base=20
        )
        self.label_annotator = sv.LabelAnnotator(
            color=sv.ColorPalette.from_hex(['#00BFFF', '#FF1493', '#FFD700']),
            text_color=sv.Color.from_hex('#000000'),
            text_position=sv.Position.BOTTOM_CENTER
        )

    def initialize_team_classifier(self):
        """Initialize team classifier with player crops"""
        logger.info("Extracting crops for team classification...")
        crops = extract_crops(
            self.video_path, 
            PLAYER_DETECTION_MODEL=self.player_model, 
            PLAYER_ID=PLAYER_ID, 
            STRIDE=self.stride
        )
        logger.info(f"Extracted {len(crops)} crops for team classification")
        
        self.team_classifier = TeamClassifier(device=self.device)
        self.team_classifier.fit(crops)
        logger.info("Team classifier fitted successfully")

    def frame_reader(self):
        """Thread to read frames from video"""
        try:
            frame_generator = sv.get_video_frames_generator(self.video_path)
            for frame_num, frame in enumerate(frame_generator):
                if self.stop_event.is_set():
                    break
                    
                self.frame_queue.put((frame_num, frame))
                
                # Update progress
                with self.frame_lock:
                    self.progress = frame_num / self.total_frames
                
                if frame_num % 100 == 0:
                    logger.info(f"Read frame {frame_num}/{self.total_frames}")
                    
            # Signal end of frames
            self.frame_queue.put((None, None))
            logger.info("Frame reader completed")
        except Exception as e:
            logger.error(f"Error in frame reader: {str(e)}")
            self.stop_event.set()
            raise

    def detection_worker(self):
        """Thread for object detection"""
        try:
            while not self.stop_event.is_set():
                frame_num, frame = self.frame_queue.get()
                
                if frame_num is None:  # End signal
                    self.detection_queue.put((None, None, None))
                    logger.info("Detection worker completed")
                    break
                
                # Detect players and field
                result = self.player_model.infer(frame, confidence=self.confidence)[0]
                detections = sv.Detections.from_inference(result)
                
                field_result = self.field_model.infer(frame, confidence=self.confidence)[0]
                key_points = sv.KeyPoints.from_inference(field_result)
                
                self.detection_queue.put((frame_num, frame, (detections, key_points)))
                self.frame_queue.task_done()
        except Exception as e:
            logger.error(f"Error in detection worker: {str(e)}")
            self.stop_event.set()
            raise

    def tracking_worker(self):
        """Thread for object tracking and team classification"""
        try:
            while not self.stop_event.is_set():
                frame_num, frame, detection_data = self.detection_queue.get()
                
                if frame_num is None:  # End signal
                    self.tracking_queue.put((None, None, None, None))
                    logger.info("Tracking worker completed")
                    break
                
                detections, key_points = detection_data
                
                # Ball and other detections processing
                ball_detections = detections[detections.class_id == BALL_ID]
                ball_detections.xyxy = sv.pad_boxes(xyxy=ball_detections.xyxy, px=10)

                all_detections = detections[detections.class_id != BALL_ID]
                all_detections = all_detections.with_nms(threshold=NMS_THRESHOLD, class_agnostic=True)
                all_detections = self.tracker.update_with_detections(detections=all_detections)

                # Separate detections by class
                goalkeepers_detections = all_detections[all_detections.class_id == GOALKEEPER_ID]
                players_detections = all_detections[all_detections.class_id == PLAYER_ID]
                referees_detections = all_detections[all_detections.class_id == REFEREE_ID]

                # Team assignment logic for players
                players_crops = [sv.crop_image(frame, xyxy) for xyxy in players_detections.xyxy]
                players_detections.class_id = self.team_classifier.predict(players_crops)

                goalkeepers_detections.class_id = resolve_goalkeepers_team_id(
                    players_detections, goalkeepers_detections)

                referees_detections.class_id -= 1

                all_detections = sv.Detections.merge([players_detections, goalkeepers_detections, referees_detections])
                all_detections.class_id = all_detections.class_id.astype(int)
                
                self.tracker_id_manager.update_mapping(all_detections.tracker_id)
                
                # Process field data for perspective transformation
                filter = key_points.confidence[0] > 0.5
                frame_reference_points = key_points.xy[0][filter] if filter.any() else None
                pitch_reference_points = np.array(self.config.vertices)[filter] if filter.any() else None
                
                tracking_data = {
                    'all_detections': all_detections,
                    'ball_detections': ball_detections,
                    'players_detections': players_detections,
                    'goalkeepers_detections': goalkeepers_detections,
                    'referees_detections': referees_detections,
                    'frame_reference_points': frame_reference_points,
                    'pitch_reference_points': pitch_reference_points
                }
                
                self.tracking_queue.put((frame_num, frame, key_points, tracking_data))
                self.detection_queue.task_done()
        except Exception as e:
            logger.error(f"Error in tracking worker: {str(e)}")
            self.stop_event.set()
            raise

    def metrics_worker(self):
        """Thread for calculating metrics and statistics"""
        try:
            while not self.stop_event.is_set():
                frame_num, frame, key_points, tracking_data = self.tracking_queue.get()
                
                if frame_num is None:  # End signal
                    self.metrics_queue.put((None, None, None, None, None))
                    logger.info("Metrics worker completed")
                    break
                
                if tracking_data is None:
                    self.tracking_queue.task_done()
                    continue
                
                all_detections = tracking_data['all_detections']
                ball_detections = tracking_data['ball_detections']
                players_detections = tracking_data['players_detections']
                referees_detections = tracking_data['referees_detections']
                frame_reference_points = tracking_data['frame_reference_points']
                pitch_reference_points = tracking_data['pitch_reference_points']
                
                # Update tracks with consistent tracking
                for class_id, tracker_id, bbox in zip(all_detections.class_id, all_detections.tracker_id, all_detections.xyxy):
                    if class_id == REFEREE_ID:
                        continue
                    
                    center_of_boxes = get_center_of_boxes(bbox)
                    # Use tracker_id as the key to ensure consistent tracking
                    self.tracks['players'][frame_num][tracker_id] = {
                        'position_transformed': center_of_boxes,
                        'class_id': class_id  # Store class_id for team identification
                    }

                # Call gait metrics estimator
                self.estimator.add_metrics(tracks=self.tracks)
                
                # Prepare player stats for overlay with robust metric retrieval
                player_stats = {}
                for tracker_id in self.tracks['players'][frame_num].keys():
                    # Safely access metrics across all frames for this tracker_id
                    stride_rates = [
                        frame_tracks[tracker_id].get('metrics', {}).get('stride_rate', 0.0)
                        for frame_num, frame_tracks in self.tracks['players'].items()
                        if tracker_id in frame_tracks and 'metrics' in frame_tracks[tracker_id]
                    ]

                    speeds = [
                        frame_tracks[tracker_id].get('metrics', {}).get('speed_kmph', 0.0)
                        for frame_num, frame_tracks in self.tracks['players'].items()
                        if tracker_id in frame_tracks and 'metrics' in frame_tracks[tracker_id]
                    ]
                    
                    # Use average stride rate if available
                    avg_stride_rate = sum(stride_rates) / len(stride_rates) if stride_rates else 0.0
                    avg_speed_kmph = sum(speeds) / len(speeds) if speeds else 1
                    player_stats[tracker_id] = {
                        'avg_stride_rate': avg_stride_rate,
                        'avg_speed_kmph': avg_speed_kmph
                    }
                    
                for tracker_id, stats in player_stats.items():
                    self.all_players_data[tracker_id].append({
                        "frame": frame_num,
                        "stride_rate": stats['avg_stride_rate'],
                        "speed": stats['avg_speed_kmph'],
                        "tracker_id": tracker_id
                    })
                
                # Perspective transformation data
                perspective_data = None
                if frame_reference_points is not None and pitch_reference_points is not None:
                    try:
                        transformer = ViewTransformer(
                            source=frame_reference_points,
                            target=pitch_reference_points
                        )
                        
                        frame_ball_xy = ball_detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                        pitch_ball_xy = transformer.transform_points(points=frame_ball_xy) if len(frame_ball_xy) > 0 else np.array([])
                        
                        players_xy = players_detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                        pitch_players_xy = transformer.transform_points(points=players_xy) if len(players_xy) > 0 else np.array([])
                        
                        referees_xy = referees_detections.get_anchors_coordinates(sv.Position.BOTTOM_CENTER)
                        pitch_referees_xy = transformer.transform_points(points=referees_xy) if len(referees_xy) > 0 else np.array([])
                        
                        perspective_data = {
                            'transformer': transformer,
                            'pitch_ball_xy': pitch_ball_xy,
                            'pitch_players_xy': pitch_players_xy,
                            'pitch_referees_xy': pitch_referees_xy
                        }
                    except Exception as e:
                        logger.warning(f"Error in perspective transformation: {str(e)}")
                
                self.metrics_queue.put((frame_num, frame, all_detections, player_stats, perspective_data))
                self.tracking_queue.task_done()
        except Exception as e:
            logger.error(f"Error in metrics worker: {str(e)}")
            self.stop_event.set()
            raise

    def rendering_worker(self):
        """Thread for rendering annotations and visualizations"""
        try:
            while not self.stop_event.is_set():
                frame_num, frame, all_detections, player_stats, perspective_data = self.metrics_queue.get()
                
                if frame_num is None:  # End signal
                    self.rendering_queue.put((None, None))
                    logger.info("Rendering worker completed")
                    break
                
                # Begin with base annotations
                annotated_frame = frame.copy()
                
                # Add player ellipses
                if all_detections is not None:
                    annotated_frame = self.ellipse_annotator.annotate(
                        scene=annotated_frame, 
                        detections=all_detections
                    )
                    
                    # Add tracker ID labels
                    labels = [f"#{tracker_id}" for tracker_id in all_detections.tracker_id]
                    annotated_frame = self.label_annotator.annotate(
                        scene=annotated_frame, 
                        detections=all_detections, 
                        labels=labels
                    )
                
                # Add stats overlay
                if player_stats:
                    annotated_frame = create_stats_overlay(annotated_frame, player_stats)
                
                # Add radar pitch overlay if perspective data available
                if perspective_data:
                    try:
                        annotated_frame = radar_pitch_overlay(
                            pitch_ball_xy=perspective_data['pitch_ball_xy'],
                            PLAYER_DETECTION=all_detections,
                            pitch_players_xy=perspective_data['pitch_players_xy'],
                            pitch_refrees_xy=perspective_data['pitch_referees_xy'],
                            CONFIG=self.config,
                            FRAME=frame,
                            ANNOTATED_FRAME=annotated_frame
                        )
                    except Exception as e:
                        logger.warning(f"Error in radar pitch overlay: {str(e)}")
                
                # Generate stride rate visualization
                try:
                    plot_stride_rate_fluctuations(
                        all_players_data=self.all_players_data,
                        frame_num=frame_num,
                        active_ids=self.tracker_id_manager.get_active_ids()
                    )
                except Exception as e:
                    logger.warning(f"Error in stride rate visualization: {str(e)}")
                
                self.rendering_queue.put((frame_num, annotated_frame))
                self.metrics_queue.task_done()
        except Exception as e:
            logger.error(f"Error in rendering worker: {str(e)}")
            self.stop_event.set()
            raise

    def video_writer(self):
        """Thread for writing frames to output video"""
        try:
            # Initialize video sink
            video_sink = sv.VideoSink(self.output_path, self.video_info)
            frame_count = 0
            
            with video_sink:
                while not self.stop_event.is_set():
                    frame_num, annotated_frame = self.rendering_queue.get()
                    
                    if frame_num is None:  # End signal
                        logger.info("Video writer completed")
                        break
                    
                    video_sink.write_frame(annotated_frame)
                    frame_count += 1
                    
                    if frame_count % 100 == 0:
                        logger.info(f"Written {frame_count} frames to video")
                    
                    self.rendering_queue.task_done()
            
            # Generate visualization video
            frames_to_video_generator(
                image_folder=str(FRAME_DIR),
                fps=self.fps,
                output_video_path=self.vis_output_path
            )
            logger.info(f"Generated visualization video at {self.vis_output_path}")
            
        except Exception as e:
            logger.error(f"Error in video writer: {str(e)}")
            self.stop_event.set()
            raise

    def process_video(self):
        """Main method to process the video with multithreading"""
        try:
            # First initialize team classifier (blocking operation)
            self.initialize_team_classifier()
            
            # Initialize tracker
            self.tracker.reset()
            
            # Create and start threads
            threads = []
            
            frame_reader_thread = threading.Thread(target=self.frame_reader)
            detection_thread = threading.Thread(target=self.detection_worker)
            tracking_thread = threading.Thread(target=self.tracking_worker)
            metrics_thread = threading.Thread(target=self.metrics_worker)
            rendering_thread = threading.Thread(target=self.rendering_worker)
            writer_thread = threading.Thread(target=self.video_writer)
            
            threads.extend([
                frame_reader_thread,
                detection_thread,
                tracking_thread,
                metrics_thread,
                rendering_thread,
                writer_thread
            ])
            
            # Start all threads
            for thread in threads:
                thread.start()
                logger.info(f"Started thread: {thread.name}")
            
            # Wait for all threads to complete
            for thread in threads:
                thread.join()
                logger.info(f"Thread completed: {thread.name}")
            
            return {
                "tracks": dict(self.tracks),
                "player_data": {str(k): v for k, v in self.all_players_data.items()}
            }
            
        except Exception as e:
            logger.error(f"Error in process_video: {str(e)}")
            self.stop_event.set()
            for thread in threads:
                if thread.is_alive():
                    thread.join()
            raise
        finally:
            # Ensure stop event is set
            self.stop_event.set()

    def get_progress(self):
        """Get the current processing progress"""
        with self.frame_lock:
            return self.progress


# API Routes
@app.get("/")
def read_root():
    return {"message": "Soccer Analytics API is running"}

@app.post("/api/analyze", response_model=ProcessingStatus)
async def analyze_video(video_request: VideoAnalysisRequest, background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())
    
    # Setup paths
    if not video_request.output_name:
        output_name = f"output_{job_id}"
    else:
        output_name = video_request.output_name
    
    output_path = str(OUTPUT_DIR / f"{output_name}.mp4")
    vis_output_path = str(OUTPUT_DIR / f"{output_name}_VIS.mp4")
    
    # Initial status
    active_jobs[job_id] = {
        "status": "initializing",
        "progress": 0.0,
        "output_path": output_path,
        "vis_output_path": vis_output_path,
        "processor": None,
        "metrics": None
    }
    
    background_tasks.add_task(
        process_video_background, 
        job_id, 
        video_request.video_path, 
        output_path, 
        vis_output_path,
        video_request.confidence,
        video_request.stride
    )
    
    return ProcessingStatus(
        job_id=job_id,
        status="initializing",
        progress=0.0,
        message="Video analysis job submitted"
    )

@app.get("/api/status/{job_id}", response_model=ProcessingStatus)
async def get_job_status(job_id: str):
    if job_id not in active_jobs:
        return ProcessingStatus(
            job_id=job_id,
            status="not_found",
            progress=0.0,
            message="Job not found"
        )
        
    job = active_jobs[job_id]
    
    if job["status"] == "processing" and job["processor"]:
        progress = job["processor"].get_progress()
        job["progress"] = progress
    
    return ProcessingStatus(
        job_id=job_id,
        status=job["status"],
        progress=job["progress"],
        message=job.get("message", "")
    )

@app.get("/api/result/{job_id}", response_model=ProcessingResult)
async def get_job_result(job_id: str):
    if job_id not in active_jobs:
        return JSONResponse(
            status_code=404,
            content={"error": "Job not found"}
        )
        
    job = active_jobs[job_id]
    
    if job["status"] != "completed":
        return JSONResponse(
            status_code=400,
            content={"error": f"Job is not completed yet. Current status: {job['status']}"}
        )
    
    return ProcessingResult(
        job_id=job_id,
        video_url=f"/api/video/{job_id}",
        visualization_url=f"/api/visualization/{job_id}",
        metrics=job["metrics"] if job["metrics"] else {}
    )

@app.get("/api/video/{job_id}")
async def get_video(job_id: str):
    if job_id not in active_jobs:
        return JSONResponse(
            status_code=404,
            content={"error": "Job not found"}
        )
        
    job = active_jobs[job_id]
    
    if job["status"] != "completed":
        return JSONResponse(
            status_code=400,
            content={"error": "Video processing not completed yet"}
        )
    
    return FileResponse(
        job["output_path"],
        media_type="video/mp4",
        filename=os.path.basename(job["output_path"])
    )

@app.get("/api/visualization/{job_id}")
async def get_visualization(job_id: str):
    if job_id not in active_jobs:
        return JSONResponse(
            status_code=404,
            content={"error": "Job not found"}
        )
        
    job = active_jobs[job_id]
    
    if job["status"] != "completed":
        return JSONResponse(
            status_code=400,
            content={"error": "Visualization not completed yet"}
        )
    
    return FileResponse(
        job["vis_output_path"],
        media_type="video/mp4",
        filename=os.path.basename(job["vis_output_path"])
    )

@app.get("/api/metrics/{job_id}")
async def get_metrics(job_id: str):
    if job_id not in active_jobs:
        return JSONResponse(
            status_code=404,
            content={"error": "Job not found"}
        )
        
    job = active_jobs[job_id]
    
    if job["status"] != "completed":
        return JSONResponse(
            status_code=400,
            content={"error": "Processing not completed yet"}
        )
    
    return JSONResponse(content=job["metrics"] if job["metrics"] else {})

@app.websocket("/ws/progress/{job_id}")
async def websocket_endpoint(websocket: WebSocket, job_id: str):
    await websocket.accept()
    
    try:
        if job_id not in active_jobs:
            await websocket.send_json({"error": "Job not found"})
            await websocket.close()
            return
            
        job = active_jobs[job_id]
        
        while job["status"] in ["initializing", "processing"]:
            if job["status"] == "processing" and job["processor"]:
                progress = job["processor"].get_progress()
                job["progress"] = progress
                
            await websocket.send_json({
                "status": job["status"],
                "progress": job["progress"],
                "message": job.get("message", "")
            })
            
            await asyncio.sleep(1)  # Update every second
            
        # Send final status
        await websocket.send_json({
            "status": job["status"],
            "progress": job["progress"],
            "message": job.get("message", "")
        })
    except Exception as e:
        logger.error(f"WebSocket error: {str(e)}")
    finally:
        await websocket.close()

async def process_video_background(job_id, video_path, output_path, vis_output_path, confidence, stride):
    """Background task to process video"""
    try:
        active_jobs[job_id]["status"] = "processing"
        active_jobs[job_id]["message"] = "Processing video frames"
        
        processor = FrameProcessor(
            video_path=video_path,
            output_path=output_path,
            vis_output_path=vis_output_path,
            confidence=confidence,
            stride=stride
        )
        
        active_jobs[job_id]["processor"] = processor
        
        # Process video
        metrics = processor.process_video()
        
        active_jobs[job_id]["status"] = "completed"
        active_jobs[job_id]["progress"] = 1.0
        active_jobs[job_id]["message"] = "Processing completed"
        active_jobs[job_id]["metrics"] = metrics
        
    except Exception as e:
        logger.error(f"Error processing video: {str(e)}")
        active_jobs[job_id]["status"] = "error"
        active_jobs[job_id]["message"] = f"Error: {str(e)}"

if __name__ == "__main__":
    uvicorn.run("soccer_analytics_api:app", host="0.0.0.0", port=8000, reload=True)