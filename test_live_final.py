import cv2
import numpy as np
import torch
import torch.jit
import pandas as pd
from pathlib import Path
import gc
import psutil
import os

torch.cuda.empty_cache() if torch.cuda.is_available() else None
gc.collect()

class Config:
    sample_rate = 500  
    window_seconds = 1.0
    step_seconds = 0.1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    screen_distance_cm = 60.0  
    screen_width_px = 1920     
    screen_height_px = 1080     
    screen_width_cm = 34.5     
    screen_height_cm = 19.4    

CFG = Config()

def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Memory cleared. Available RAM: {psutil.virtual_memory().available / (1024**3):.1f} GB")

# Load model
def load_model():
    clear_memory()
    try:
        model = torch.jit.load('eog_gaze_model.ts')
        print("Loaded TorchScript model")
    except Exception as e:
        print(f"TorchScript load failed: {e}")
        try:
            from improved_eog_gaze_estimation import ImprovedEOGNet
            checkpoint = torch.load('best_eog_model.pt', map_location=CFG.device)
            model = ImprovedEOGNet()
            model.load_state_dict(checkpoint['model'])
            model.to(CFG.device)
            print("Loaded PyTorch model")
        except Exception as e2:
            print(f"PyTorch model load failed: {e2}")
            
    
    model.eval()
    return model

# Preprocessing functions
def butter_bandpass_filter(data, low=0.05, high=30.0, fs=256.0, order=4):
    from scipy import signal
    nyq = 0.5 * fs
    b, a = signal.butter(order, [low/nyq, high/nyq], btype='band')
    return signal.filtfilt(b, a, data, axis=0)

def preprocess_eog(eog_values):
    if len(eog_values) == 0:
        return np.zeros((256, 4), dtype=np.float32)
    filtered = butter_bandpass_filter(eog_values, 0.05, 30.0, CFG.sample_rate)
    mu, std = filtered.mean(axis=0, keepdims=True), filtered.std(axis=0, keepdims=True) + 1e-8
    return (filtered - mu) / std

# Prediction function
@torch.no_grad()
def predict_gaze(model, eog_window, device):
    if eog_window.size == 0:
        return np.array([0.0, 0.0])
    x = torch.from_numpy(eog_window).float().unsqueeze(0).permute(0,2,1).to(device)
    return model(x).cpu().numpy()[0]

# Coordinate mapping functions
def gaze_to_screen(gaze_angles, screen_w=1366, screen_h=768, dist_cm=60.0):
    hor_deg, ver_deg = gaze_angles
    
    # Convert to radians
    hor_rad = np.deg2rad(hor_deg)
    ver_rad = np.deg2rad(ver_deg)
    
    hor_cm = dist_cm * np.tan(hor_rad)
    ver_cm = dist_cm * np.tan(ver_rad)
    
    # Convert cm to pixels for 15.6-inch screen
    px_per_cm_x = screen_w / CFG.screen_width_cm
    px_per_cm_y = screen_h / CFG.screen_height_cm
    
    # Convert to pixel coordinates (origin at screen center)
    x_px = int(screen_w/2 + hor_cm * px_per_cm_x)
    y_px = int(screen_h/2 - ver_cm * px_per_cm_y)
    
    # Clamp to screen boundaries
    x_px = np.clip(x_px, 0, screen_w-1)
    y_px = np.clip(y_px, 0, screen_h-1)
    
    return x_px, y_px

def gaze_to_screen_fov(gaze_angles, screen_w=1366, screen_h=768, dist_cm=60.0):
    hor_deg, ver_deg = gaze_angles
    
    half_width_cm = CFG.screen_width_cm / 2
    half_height_cm = CFG.screen_height_cm / 2
    
    max_hor_angle = np.rad2deg(np.arctan(half_width_cm / dist_cm))
    max_ver_angle = np.rad2deg(np.arctan(half_height_cm / dist_cm))
    
    # Normalize angles to [-1, 1] range
    hor_norm = np.clip(hor_deg / max_hor_angle, -1, 1)
    ver_norm = np.clip(ver_deg / max_ver_angle, -1, 1)
    
    # Convert to screen coordinates
    x_px = int(screen_w/2 * (1 + hor_norm))
    y_px = int(screen_h/2 * (1 - ver_norm))
    
    # Clamp to screen boundaries
    x_px = np.clip(x_px, 0, screen_w-1)
    y_px = np.clip(y_px, 0, screen_h-1)
    
    return x_px, y_px, max_hor_angle, max_ver_angle

class EOGDataLoader:
    def __init__(self, data_path, sample_rate=256.0, window_seconds=1.0, step_seconds=0.25):
        self.data_path = Path(data_path)
        self.sample_rate = sample_rate
        self.window_seconds = window_seconds
        self.step_seconds = step_seconds
        self.win_samples = int(sample_rate * window_seconds)
        self.step_samples = int(sample_rate * step_seconds)
        
        print(f"Loading EOG data from: {data_path}")
        try:
            eog_signal = pd.read_csv(data_path)[['E1','E2','E3','E4']].values.astype(np.float32)
            self.eog_signal_proc = preprocess_eog(eog_signal)
        except Exception as e:
            print(f"Error loading EOG data: {e}")
            
        
        self.total_windows = (len(self.eog_signal_proc) - self.win_samples) // self.step_samples + 1
        self.current_idx = 0
        print(f"Loaded {self.total_windows} windows from EOG data")
    
    def get_next_window(self):
        if self.current_idx >= self.total_windows:
            self.current_idx = 0
        
        start_idx = self.current_idx * self.step_samples
        window = self.eog_signal_proc[start_idx:start_idx + self.win_samples]
        self.current_idx += 1
        return window
    
    def has_more_data(self):
        return self.current_idx < self.total_windows

def main():
    clear_memory()
    
    print("Loading model...")
    model = load_model()
    device = torch.device(CFG.device)

    eog_data_path = 'G:/project/BSP - Copy/Dataset_Stationary/Dataset_Stationary/S1/csv_converted/eog_data.csv'
    eog_loader = EOGDataLoader(eog_data_path, CFG.sample_rate, CFG.window_seconds, CFG.step_seconds)
    
    screen_w, screen_h = CFG.screen_width_px, CFG.screen_height_px
    distance_cm = CFG.screen_distance_cm
    
    half_width_cm = CFG.screen_width_cm / 2
    half_height_cm = CFG.screen_height_cm / 2
    max_hor_angle = np.rad2deg(np.arctan(half_width_cm / distance_cm))
    max_ver_angle = np.rad2deg(np.arctan(half_height_cm / distance_cm))
    
    print(f"15.6-inch Screen Configuration:")
    print(f"  Screen size: {CFG.screen_width_cm} x {CFG.screen_height_cm} cm")
    print(f"  Resolution: {screen_w} x {screen_h} pixels (reduced for memory)")
    print(f"  Distance: {distance_cm} cm")
    print(f"  Horizontal FOV: ±{max_hor_angle:.1f}°")
    print(f"  Vertical FOV: ±{max_ver_angle:.1f}°")
    
    window_name = 'Live Gaze Tracking - 15.6" Laptop'
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, screen_w, screen_h)
    
    canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
    
    print("Starting live gaze tracking for 15.6-inch laptop...")
    print("Press ESC to exit, SPACE to pause/resume, 1/2 to switch mapping methods")
    
    gaze_history = []
    max_history = 20    
    paused = False
    use_trig_method = True  
    
    try:
        while True:
            # Create frame efficiently
            frame = canvas.copy()
            
            if not paused and eog_loader.has_more_data():
                eog_window = eog_loader.get_next_window()
                gaze_angles = predict_gaze(model, eog_window, device)
                
                # Use selected coordinate mapping method
                if use_trig_method:
                    x_px, y_px = gaze_to_screen(gaze_angles, screen_w, screen_h, distance_cm)
                    method_name = "Trigonometric"
                else:
                    x_px, y_px, max_hor, max_ver = gaze_to_screen_fov(gaze_angles, screen_w, screen_h, distance_cm)
                    method_name = "FOV-based"
                
                gaze_history.append((x_px, y_px))
                if len(gaze_history) > max_history:
                    gaze_history.pop(0)
            
            # Draw calibration points and FOV boundaries
            center_x, center_y = screen_w//2, screen_h//2
            
            boundary_color = (50, 50, 50)
            cv2.rectangle(frame, (50, 50), (screen_w-50, screen_h-50), boundary_color, 2)
            
            cv2.circle(frame, (center_x, center_y), 6, (100, 100, 100), -1)
            cv2.circle(frame, (center_x, center_y), 8, (150, 150, 150), 2)
            
            # Draw gaze trail
            for i, (x, y) in enumerate(gaze_history):
                alpha = i / len(gaze_history)
                radius = int(6 * alpha + 2) 
                color = (0, int(255 * alpha), int(255 * (1-alpha)))
                cv2.circle(frame, (x, y), radius, color, -1)
            
            # Draw current gaze point
            if gaze_history:
                current_x, current_y = gaze_history[-1]
                cv2.circle(frame, (current_x, current_y), 10, (0, 255, 255), -1)
                cv2.circle(frame, (current_x, current_y), 12, (0, 255, 0), 2)
                
                # Display coordinates and angles
                coord_text = f"Gaze: ({current_x}, {current_y}) | Angles: ({gaze_angles[0]:.1f}°, {gaze_angles[1]:.1f}°)"
                cv2.putText(frame, coord_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
         
            info_text = f"Window: {eog_loader.current_idx}/{eog_loader.total_windows} | Method: {method_name}"
            cv2.putText(frame, info_text, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
         
            fov_text = f"FOV: ±{max_hor_angle:.1f}°H, ±{max_ver_angle:.1f}°V | Screen: 15.6-inch"
            cv2.putText(frame, fov_text, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            
            # Display controls
            controls_text = "ESC=Exit, SPACE=Pause, 1/2=Switch Methods, R=Reset"
            cv2.putText(frame, controls_text, (10, screen_h - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
            
            if paused:
                cv2.putText(frame, "PAUSED - Press SPACE to resume", (screen_w//2 - 120, 40), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1)
            
            cv2.imshow(window_name, frame)
            
            key = cv2.waitKey(30)
            if key == 27:  # ESC
                break
            elif key == 32:  # SPACE
                paused = not paused
            elif key == ord('r'):  # R - Reset
                eog_loader.current_idx = 0
                gaze_history = []
                print("Reset gaze tracking")
            elif key == ord('1'):  # Switch to trigonometric method
                use_trig_method = True
                print("Switched to trigonometric mapping")
            elif key == ord('2'):  # Switch to FOV method
                use_trig_method = False
                print("Switched to FOV-based mapping")
            elif key == ord('c'):  # Clear memory
                clear_memory()
                
    except Exception as e:
        print(f"Error during execution: {e}")
    finally:
        # Cleanup
        cv2.destroyAllWindows()
        clear_memory()
        print("Program exited cleanly")

if __name__ == "__main__":
    main()