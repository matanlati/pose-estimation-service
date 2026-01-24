from fastapi import FastAPI, HTTPException
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import tempfile
import requests
import os
from datetime import datetime
from exercise_analyzer import ExerciseAnalyzer
from models import AnalysisResponse, VideoRequest

app = FastAPI(title="Exercise Form Analysis API")

def draw_landmarks(frame, landmarks, connections=None):
    """Draw pose landmarks on frame"""
    h, w, _ = frame.shape
    
    # Draw connections
    if connections:
        for connection in connections:
            start_idx = connection[0]
            end_idx = connection[1]
            
            if start_idx < len(landmarks) and end_idx < len(landmarks):
                start = landmarks[start_idx]
                end = landmarks[end_idx]
                
                start_point = (int(start.x * w), int(start.y * h))
                end_point = (int(end.x * w), int(end.y * h))
                
                cv2.line(frame, start_point, end_point, (0, 255, 0), 2)
    
    # Draw landmarks
    for landmark in landmarks:
        x = int(landmark.x * w)
        y = int(landmark.y * h)
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
    
    return frame

def draw_text_with_background(frame, text, position, font_scale=0.6, thickness=2, 
                                bg_color=(0, 0, 0), text_color=(255, 255, 255)):
    """Draw text with background for better visibility"""
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    # Get text size
    (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    
    x, y = position
    
    # Draw background rectangle
    cv2.rectangle(frame, 
                  (x - 5, y - text_height - 5),
                  (x + text_width + 5, y + baseline + 5),
                  bg_color, -1)
    
    # Draw text
    cv2.putText(frame, text, (x, y), font, font_scale, text_color, thickness)
    
    return text_height + baseline + 10

def download_video(url: str) -> str:
    """Download video from URL to temporary file"""
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        for chunk in response.iter_content(chunk_size=8192):
            temp_file.write(chunk)
        
        temp_file.close()
        return temp_file.name
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to download video: {str(e)}")

def download_pose_model():
    """Download MediaPipe pose landmarker model if not exists"""
    import urllib.request
    
    model_path = "pose_landmarker_lite.task"
    
    if not os.path.exists(model_path):
        model_url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
        print(f"Downloading pose model to {model_path}...")
        urllib.request.urlretrieve(model_url, model_path)
        print("Model downloaded successfully!")
    
    return model_path

# Pose connections for drawing skeleton
POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),  # Arms
    (11, 23), (12, 24), (23, 24),  # Torso
    (23, 25), (25, 27), (27, 29), (27, 31),  # Left leg
    (24, 26), (26, 28), (28, 30), (28, 32),  # Right leg
]

@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_exercise(request: VideoRequest):
    """
    Analyze exercise form from video URL and create annotated output video
    
    Supported exercise types:
    - squat
    - pushup
    - bicep_curl
    """
    video_path = None
    
    try:
        # Download video
        video_path = download_video(str(request.video_url))
        
        # Get model path
        model_path = download_pose_model()
        
        # Initialize analyzer
        analyzer = ExerciseAnalyzer(request.exercise_type,request.side)
        
        # Open video
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file")
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create output filename
        if request.output_filename:
            output_path = f"output_videos/{request.output_filename}"
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = f"output_videos/{request.exercise_type}_{timestamp}.mp4"
        
        # Create output directory if it doesn't exist
        os.makedirs("output_videos", exist_ok=True)
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Create PoseLandmarker
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        with vision.PoseLandmarker.create_from_options(options) as landmarker:
            frame_count = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                
                if not ret:
                    break
                
                # Convert BGR to RGB
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Create MediaPipe Image
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                
                # Calculate timestamp in milliseconds
                timestamp_ms = int((frame_count / fps) * 1000)
                
                # Detect pose landmarks
                detection_result = landmarker.detect_for_video(mp_image, timestamp_ms)
                
                if detection_result.pose_landmarks:
                    # Get first person's landmarks
                    landmarks = detection_result.pose_landmarks[0]
                    
                    # Draw skeleton
                    frame = draw_landmarks(frame, landmarks, POSE_CONNECTIONS)
                    
                    # Analyze frame
                    angle, feedback, stage = analyzer.analyze_frame(landmarks)
                    
                    # Draw information overlay
                    y_offset = 30
                    
                    # Rep counter (top left)
                    y_offset += draw_text_with_background(
                        frame, f"Reps: {analyzer.rep_count}", (10, y_offset),
                        font_scale=1.0, thickness=2, bg_color=(0, 100, 0)
                    )
                    
                    # Stage
                    y_offset += draw_text_with_background(
                        frame, f"Stage: {stage.upper()}", (10, y_offset),
                        font_scale=0.7, thickness=2
                    )
                    
                    # Current quality
                    if analyzer.stage:
                        quality_color = (0, 255, 0) if analyzer.current_quality >= 80 else \
                                      (0, 165, 255) if analyzer.current_quality >= 60 else (0, 0, 255)
                        y_offset += draw_text_with_background(
                            frame, f"Quality: {int(analyzer.current_quality)}%", (10, y_offset),
                            font_scale=0.7, thickness=2, bg_color=quality_color
                        )
                    
                    # Feedback (bottom left)
                    feedback_y = height - 20
                    if analyzer.current_rep_feedback:
                        for fb in reversed(analyzer.current_rep_feedback[-3:]):  # Show last 3 feedback items
                            draw_text_with_background(
                                frame, fb, (10, feedback_y),
                                font_scale=0.6, thickness=2, bg_color=(0, 0, 150)
                            )
                            feedback_y -= 30
                    
                    # Angle display (top right)
                    if angle:
                        draw_text_with_background(
                            frame, f"Angle: {int(angle)}", (width - 150, 30),
                            font_scale=0.7, thickness=2
                        )
                
                # Write frame to output video
                out.write(frame)
                frame_count += 1
        
        cap.release()
        out.release()
        
        # Calculate overall statistics
        if analyzer.all_qualities:
            avg_quality = sum(analyzer.all_qualities) / len(analyzer.all_qualities)
        else:
            avg_quality = 0.0
        
        # Generate overall feedback
        overall_feedback = []
        if analyzer.rep_count == 0:
            overall_feedback.append("No reps detected. Ensure full range of motion.")
        elif avg_quality < 70:
            overall_feedback.append("Form needs improvement. Focus on the feedback shown in video.")
        elif avg_quality >= 90:
            overall_feedback.append("Excellent form! Keep it up.")
        else:
            overall_feedback.append("Good form overall with room for improvement.")
        
        return AnalysisResponse(
            total_reps=analyzer.rep_count,
            average_quality=round(avg_quality, 2),
            output_video_path=os.path.abspath(output_path),
            overall_feedback=overall_feedback,
            success=True
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
    
    finally:
        # Cleanup temporary video
        if video_path:
            try:
                os.unlink(video_path)
            except:
                pass

@app.get("/")
async def root():
    return {
        "message": "Exercise Form Analysis API",
        "endpoints": {
            "/analyze": "POST - Analyze exercise video and generate annotated output",
            "/docs": "GET - API documentation"
        },
        "supported_exercises": ["squat", "pushup", "bicep_curl"],
        "note": "Output videos are saved to ./output_videos/ directory"
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy"}

# Run with: uvicorn filename:app --reload