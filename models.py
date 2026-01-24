from typing import List
from typing import Optional
from pydantic import BaseModel, HttpUrl


class VideoRequest(BaseModel):
    video_url: HttpUrl
    exercise_type: str = "squat"  # squat, pushup, bicep_curl, etc
    side: str = "left"  # left or right side for analysis
    output_filename: Optional[str] = None  # Optional custom output filename

class AnalysisResponse(BaseModel):
    total_reps: int
    average_quality: float
    output_video_path: str
    overall_feedback: List[str]
    success: bool