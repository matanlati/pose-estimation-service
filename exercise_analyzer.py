
import numpy as np


class ExerciseAnalyzer:
    def __init__(self, exercise_type: str,side: str = "left"):
        self.exercise_type = exercise_type.lower()
        self.side = side.lower()
        self.rep_count = 0
        self.stage = None
        self.current_rep_feedback = []
        self.current_quality = 100.0
        self.all_qualities = []
        
    def calculate_angle(self, a, b, c):
        """Calculate angle between three points"""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians * 180.0 / np.pi)
        
        if angle > 180.0:
            angle = 360 - angle
            
        return angle
    
    def get_landmark_coords(self, landmarks, landmark_idx):
        """Extract x, y coordinates for a landmark by index"""
        landmark = landmarks[landmark_idx]
        return [landmark.x, landmark.y]
    
    def analyze_squat(self, landmarks, side: str = "left"):
        """Analyze squat form"""
        try:
            # MediaPipe pose landmark indices
            # 23: LEFT_HIP, 25: LEFT_KNEE, 27: LEFT_ANKLE, 11: LEFT_SHOULDER
            if side == "left":
                hip = self.get_landmark_coords(landmarks, 23)
                knee = self.get_landmark_coords(landmarks, 25)
                ankle = self.get_landmark_coords(landmarks, 27)
                shoulder = self.get_landmark_coords(landmarks, 11)
            else:
                hip = self.get_landmark_coords(landmarks, 24)
                knee = self.get_landmark_coords(landmarks, 26)
                ankle = self.get_landmark_coords(landmarks, 28)
                shoulder = self.get_landmark_coords(landmarks, 12)
            
            # Calculate knee angle
            knee_angle = self.calculate_angle(hip, knee, ankle)
            
            feedback = []
            quality_score = 100.0
            
            # Rep counting logic
            if knee_angle > 160:
                if self.stage == "down":
                    self.rep_count += 1
                    self.all_qualities.append(self.current_quality)
                    self.current_rep_feedback = []
                    self.current_quality = 100.0
                self.stage = "up"
            
            if knee_angle < 100:
                self.stage = "down"
                
                # Check depth
                if knee_angle > 90:
                    feedback.append("Go deeper")
                    quality_score -= 15
                
                # Check if knees are going past toes (approximation)
                if knee[0] > ankle[0] + 0.05:
                    feedback.append("Knees too far forward")
                    quality_score -= 10
            
            # Check back alignment
            if abs(shoulder[0] - hip[0]) > 0.1:
                feedback.append("Keep torso upright")
                quality_score -= 10
            
            # Update current rep quality
            if quality_score < self.current_quality:
                self.current_quality = quality_score
                self.current_rep_feedback = feedback
            
            return knee_angle, feedback, self.stage or "start"
            
        except Exception as e:
            return None, [f"Error: {str(e)}"], "error"
    
    def analyze_pushup(self, landmarks, side:str = "left"):
        """Analyze push-up form"""
        try:
            # 11: LEFT_SHOULDER, 13: LEFT_ELBOW, 15: LEFT_WRIST, 23: LEFT_HIP
            if side == "left":
                shoulder = self.get_landmark_coords(landmarks, 11)
                elbow = self.get_landmark_coords(landmarks, 13)
                wrist = self.get_landmark_coords(landmarks, 15)
                hip = self.get_landmark_coords(landmarks, 23)
            else:
                shoulder = self.get_landmark_coords(landmarks, 12)
                elbow = self.get_landmark_coords(landmarks, 14)
                wrist = self.get_landmark_coords(landmarks, 16)
                hip = self.get_landmark_coords(landmarks, 24)
            # Calculate elbow angle
            elbow_angle = self.calculate_angle(shoulder, elbow, wrist)
            
            feedback = []
            quality_score = 100.0
            
            # Rep counting
            if elbow_angle > 100:
                if self.stage == "down":
                    self.rep_count += 1
                    self.all_qualities.append(self.current_quality)
                    self.current_rep_feedback = []
                    self.current_quality = 100.0
                self.stage = "up"
            
            if elbow_angle < 90:
                self.stage = "down"
                
                if elbow_angle > 70:
                    feedback.append("Go lower")
                    quality_score -= 15
            
            # Check body alignment
            knee = self.get_landmark_coords(landmarks, 25)
            body_angle = self.calculate_angle(shoulder, hip, knee)
            if body_angle < 160:
                feedback.append("Keep body straight")
                quality_score -= 15
            
            if quality_score < self.current_quality:
                self.current_quality = quality_score
                self.current_rep_feedback = feedback
            
            return elbow_angle, feedback, self.stage or "start"
            
        except Exception as e:
            return None, [f"Error: {str(e)}"], "error"
    
    def analyze_bicep_curl(self, landmarks, side: str = "left"):
        """Analyze bicep curl form"""
        try:
            # 11: LEFT_SHOULDER, 13: LEFT_ELBOW, 15: LEFT_WRIST
            if side == "left":
                shoulder = self.get_landmark_coords(landmarks, 11)
                elbow = self.get_landmark_coords(landmarks, 13)
            else:
                shoulder = self.get_landmark_coords(landmarks, 12)
                elbow = self.get_landmark_coords(landmarks, 14)
            wrist = self.get_landmark_coords(landmarks, 15)
            
            # Calculate elbow angle
            elbow_angle = self.calculate_angle(shoulder, elbow, wrist)
            
            feedback = []
            quality_score = 100.0
            
            # Rep counting
            if elbow_angle > 160:
                if self.stage == "up":
                    self.rep_count += 1
                    self.all_qualities.append(self.current_quality)
                    self.current_rep_feedback = []
                    self.current_quality = 100.0
                self.stage = "down"
            
            if elbow_angle < 40:
                self.stage = "up"
            
            # Check elbow position
            if abs(elbow[0] - shoulder[0]) > 0.15:
                feedback.append("Keep elbows close")
                quality_score -= 10
            
            if quality_score < self.current_quality:
                self.current_quality = quality_score
                self.current_rep_feedback = feedback
            
            return elbow_angle, feedback, self.stage or "start"
            
        except Exception as e:
            return None, [f"Error: {str(e)}"], "error"
    
    def analyze_frame(self, landmarks):
        """Route to appropriate exercise analyzer"""
        if self.exercise_type == "squat":
            return self.analyze_squat(landmarks,self.side)
        elif self.exercise_type == "pushup":
            return self.analyze_pushup(landmarks,self.side)
        elif self.exercise_type == "bicep_curl":
            return self.analyze_bicep_curl(landmarks,self.side)
        else:
            return None, ["Unknown exercise type"], "error"
