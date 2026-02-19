import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
import time

class EnhancedCheatingDetector:
    def __init__(self, model_path):
        print("🔄 Loading model...")
        try:
            self.model = load_model(model_path)
            print("✅ Model loaded successfully!")
        except Exception as e:
            print(f"❌ Model loading failed: {e}")
            return
        
        self.prediction_history = []
        self.history_size = 10
        self.confidence_threshold = 0.7  # Increased threshold for better accuracy
        
    def preprocess_frame(self, frame):
        """Enhanced preprocessing"""
        # Convert BGR to RGB (important!)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_resized = cv2.resize(frame_rgb, (224, 224))
        frame_normalized = frame_resized / 255.0
        frame_batch = np.expand_dims(frame_normalized, axis=0)
        return frame_batch
    
    def debug_prediction(self, frame):
        """Show debug information"""
        processed_frame = self.preprocess_frame(frame)
        prediction = self.model.predict(processed_frame, verbose=0)
        confidence = prediction[0][0]
        
        print(f"🔍 Raw confidence: {confidence:.4f}")
        
        # Apply smoothing
        self.prediction_history.append(confidence)
        if len(self.prediction_history) > self.history_size:
            self.prediction_history.pop(0)
        
        smoothed_confidence = np.mean(self.prediction_history)
        print(f"📊 Smoothed confidence: {smoothed_confidence:.4f}")
        
        return smoothed_confidence
    
    def run_enhanced_detection(self):
        """Enhanced detection with debugging"""
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        if not cap.isOpened():
            print("❌ Error: Could not open webcam")
            return
        
        print("🚀 Starting ENHANCED cheating detection...")
        print("📋 Debug mode activated - check console for confidence values")
        print("   - Normal behavior should show confidence < 0.3")
        print("   - Cheating behavior should show confidence > 0.7")
        print("-" * 50)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Error: Could not read frame")
                break
            
            # Flip for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Get prediction with debug info
            confidence = self.debug_prediction(frame)
            
            # Enhanced thresholding
            if confidence > self.confidence_threshold:
                status = "CHEATING"
                color = (0, 0, 255)  # Red
                confidence_percent = confidence * 100
            elif confidence > 0.4:  # Suspicious range
                status = "SUSPICIOUS"
                color = (0, 165, 255)  # Orange
                confidence_percent = confidence * 100
            else:
                status = "NOT CHEATING"
                color = (0, 255, 0)  # Green
                confidence_percent = (1 - confidence) * 100
            
            # Display enhanced information
            cv2.putText(frame, f"Status: {status}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(frame, f"Confidence: {confidence_percent:.1f}%", (10, 70), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.putText(frame, f"Threshold: {self.confidence_threshold}", (10, 100), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Visual indicators
            if status == "CHEATING":
                cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 255), 10)
                cv2.putText(frame, "ALERT! CHEATING DETECTED", (50, 130), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            cv2.imshow('Enhanced Cheating Detection', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('+'):  # Increase threshold
                self.confidence_threshold = min(0.9, self.confidence_threshold + 0.05)
                print(f"📈 Threshold increased to: {self.confidence_threshold}")
            elif key == ord('-'):  # Decrease threshold
                self.confidence_threshold = max(0.3, self.confidence_threshold - 0.05)
                print(f"📉 Threshold decreased to: {self.confidence_threshold}")
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    detector = EnhancedCheatingDetector("cheating_detection_model.h5")
    detector.run_enhanced_detection()