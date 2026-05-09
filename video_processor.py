import cv2
import os
import tempfile
import requests
from datetime import datetime
from dataclasses import dataclass
from typing import Optional

import pose_detector
import overlay_renderer
from exercises import get_exercise
from exercises.base import BaseExercise

OUTPUT_DIR = "output_videos"


@dataclass
class ProcessingResult:
    output_path: str
    total_reps: int
    average_quality: float
    overall_feedback: list


def download_video(url: str) -> str:
    response = requests.get(url, stream=True, timeout=30)
    response.raise_for_status()
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    for chunk in response.iter_content(chunk_size=8192):
        tmp.write(chunk)
    tmp.close()
    return tmp.name


def save_upload(data: bytes) -> str:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp.write(data)
    tmp.close()
    return tmp.name


def _output_path(exercise_type: str, output_filename: Optional[str]) -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    if output_filename:
        return os.path.join(OUTPUT_DIR, output_filename)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(OUTPUT_DIR, f"{exercise_type}_{ts}.mp4")


def _run_pipeline(
    video_path: str,
    exercise: BaseExercise,
    out_path: str,
) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video file")

    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
    model_path = pose_detector.ensure_model()

    with pose_detector.create_landmarker(model_path) as landmarker:
        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp_ms = int((frame_idx / fps) * 1000)
            landmarks = pose_detector.detect(landmarker, rgb, timestamp_ms)

            if landmarks is not None:
                frame = overlay_renderer.draw_skeleton(frame, landmarks)
                result = exercise.analyze_frame(landmarks)
                frame = overlay_renderer.draw_metrics(frame, result)

            writer.write(frame)
            frame_idx += 1

    cap.release()
    writer.release()


def _build_result(exercise: BaseExercise, out_path: str) -> ProcessingResult:
    avg_quality = (
        sum(exercise.all_qualities) / len(exercise.all_qualities)
        if exercise.all_qualities else 0.0
    )
    overall_feedback = []
    if exercise.rep_count == 0:
        overall_feedback.append("No reps detected. Ensure full range of motion.")
    elif avg_quality < 70:
        overall_feedback.append("Form needs improvement. Focus on the feedback shown in video.")
    elif avg_quality >= 90:
        overall_feedback.append("Excellent form! Keep it up.")
    else:
        overall_feedback.append("Good form overall with room for improvement.")

    return ProcessingResult(
        output_path=out_path,
        total_reps=exercise.rep_count,
        average_quality=round(avg_quality, 2),
        overall_feedback=overall_feedback,
    )


def process_video(
    video_url: str,
    exercise_type: str,
    side: str = "left",
    output_filename: Optional[str] = None,
) -> ProcessingResult:
    exercise = get_exercise(exercise_type, side)
    out_path = _output_path(exercise_type, output_filename)
    video_path = None
    try:
        video_path = download_video(video_url)
        _run_pipeline(video_path, exercise, out_path)
    finally:
        if video_path:
            try:
                os.unlink(video_path)
            except OSError:
                pass
    return _build_result(exercise, out_path)


def process_upload(
    file_data: bytes,
    exercise_type: str,
    side: str = "left",
    output_filename: Optional[str] = None,
) -> ProcessingResult:
    exercise = get_exercise(exercise_type, side)
    out_path = _output_path(exercise_type, output_filename)
    video_path = None
    try:
        video_path = save_upload(file_data)
        _run_pipeline(video_path, exercise, out_path)
    finally:
        if video_path:
            try:
                os.unlink(video_path)
            except OSError:
                pass
    return _build_result(exercise, out_path)
