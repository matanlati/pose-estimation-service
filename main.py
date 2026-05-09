import os
import requests as http_requests
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles

from models import AnalysisResponse, VideoRequest
from exercises import SUPPORTED_EXERCISES
from video_processor import process_video, OUTPUT_DIR

os.makedirs(OUTPUT_DIR, exist_ok=True)

app = FastAPI(title="Exercise Form Analysis API")
app.mount("/videos", StaticFiles(directory=OUTPUT_DIR), name="videos")


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_exercise(request: VideoRequest, http_request: Request):
    try:
        result = process_video(
            video_url=str(request.video_url),
            exercise_type=request.exercise_type,
            side=request.side,
            output_filename=request.output_filename,
        )
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except http_requests.HTTPError as e:
        raise HTTPException(status_code=400, detail=f"Failed to download video: {e}")
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")

    filename = os.path.basename(result.output_path)
    video_url = str(http_request.base_url) + f"videos/{filename}"

    return AnalysisResponse(
        total_reps=result.total_reps,
        average_quality=result.average_quality,
        output_video_url=video_url,
        overall_feedback=result.overall_feedback,
        success=True,
    )


@app.get("/")
async def root():
    return {
        "message": "Exercise Form Analysis API",
        "endpoints": {
            "/analyze": "POST - Analyze exercise video",
            "/videos/{filename}": "GET - Stream annotated output video",
            "/docs": "GET - API documentation",
        },
        "supported_exercises": SUPPORTED_EXERCISES,
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy"}
