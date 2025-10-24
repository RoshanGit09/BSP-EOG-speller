# import cv2
# import numpy as np
# import torch
# import torch.jit
# from pathlib import Path

# # Configuration (match your training config)
# class Config:
#     sample_rate = 260.0
#     window_seconds = 1.0
#     device = "cuda" if torch.cuda.is_available() else "cpu"

# CFG = Config()

# # Load your trained model
# def load_model(model_path='eog_gaze_model.ts'):
#     model = torch.jit.load(model_path)
#     model.eval()
#     return model

# # Preprocessing functions (from your notebook)
# def butter_bandpass_filter(data, low=0.05, high=10.0, fs=260.0, order=4):
#     from scipy import signal
#     nyq = 0.5 * fs
#     b, a = signal.butter(order, [low/nyq, high/nyq], btype='band')
#     return signal.filtfilt(b, a, data, axis=0)

# def preprocess_eog(eog_values):
#     filtered = butter_bandpass_filter(eog_values, 0.05, 10.0, CFG.sample_rate)
#     mu, std = filtered.mean(axis=0, keepdims=True), filtered.std(axis=0, keepdims=True) + 1e-8
#     return (filtered - mu) / std

# # Prediction function (from your notebook)
# @torch.no_grad()
# def predict_gaze(model, eog_window, device):
#     x = torch.from_numpy(eog_window).float().unsqueeze(0).permute(0,2,1).to(device)
#     return model(x).cpu().numpy()[0]

# # Gaze to screen coordinates (from your notebook)
# def gaze_to_screen(gaze_angles, screen_w=1920, screen_h=1080, dist_cm=60, fov_deg=30):
#     hor, ver = gaze_angles
    
#     # Convert angles to centimeters
#     hor_cm = dist_cm * np.tan(np.deg2rad(hor))
#     ver_cm = dist_cm * np.tan(np.deg2rad(ver))

#     # Convert centimeters to pixels
#     cm_to_px_x = (screen_w/2) / (dist_cm * np.tan(np.deg2rad(fov_deg)))
#     cm_to_px_y = (screen_h/2) / (dist_cm * np.tan(np.deg2rad(fov_deg)))

#     x_px = int(screen_w/2 + hor_cm * cm_to_px_x)
#     y_px = int(screen_h/2 - ver_cm * cm_to_px_y)

#     return np.clip(x_px, 0, screen_w-1), np.clip(y_px, 0, screen_h-1)

# # EOG data acquisition simulation (REPLACE THIS WITH YOUR ACTUAL EOG HARDWARE INTERFACE)
# class EOGAcquisition:
#     def __init__(self, sample_rate=260.0, buffer_seconds=1.0):
#         self.sample_rate = sample_rate
#         self.buffer_size = int(sample_rate * buffer_seconds)
#         self.buffer = np.zeros((self.buffer_size, 4), dtype=np.float32)
#         self.current_idx = 0
        
#     def add_sample(self, e1, e2, e3, e4):
#         """Add a new EOG sample to the buffer"""
#         self.buffer[self.current_idx] = [e1, e2, e3, e4]
#         self.current_idx = (self.current_idx + 1) % self.buffer_size
        
#     def get_buffer(self):
#         """Get the current window of EOG data"""
#         # Return the most recent window (properly ordered)
#         if self.current_idx == 0:
#             return self.buffer
#         else:
#             return np.concatenate([self.buffer[self.current_idx:], 
#                                  self.buffer[:self.current_idx]], axis=0)

# def simulate_eog_data():
#     """Simulate EOG data - REPLACE WITH YOUR ACTUAL EOG HARDWARE"""
#     # Simulating EOG signals with some noise and eye movement patterns
#     t = np.linspace(0, 1, int(CFG.sample_rate))
    
#     # Simulate horizontal eye movements
#     hor_movement = 50 * np.sin(2 * np.pi * 0.5 * t)  # 0.5 Hz horizontal movement
    
#     # Simulate vertical eye movements  
#     ver_movement = 30 * np.sin(2 * np.pi * 0.3 * t)  # 0.3 Hz vertical movement
    
#     # Simulate 4 EOG channels with correlations
#     e1 = hor_movement + np.random.normal(0, 5, len(t))
#     e2 = -hor_movement + np.random.normal(0, 5, len(t))
#     e3 = ver_movement + np.random.normal(0, 5, len(t))
#     e4 = -ver_movement + np.random.normal(0, 5, len(t))
    
#     return np.column_stack([e1, e2, e3, e4])

# def main():
#     # Initialize
#     print("Loading model...")
#     model = load_model('eog_gaze_model.ts')
#     device = torch.device(CFG.device)
    
#     # Screen setup
#     screen_w, screen_h = 1920, 1080
    
#     # Create fullscreen window
#     cv2.namedWindow('Live Gaze Tracking', cv2.WND_PROP_FULLSCREEN)
#     cv2.setWindowProperty('Live Gaze Tracking', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
#     # Create black canvas
#     canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
    
#     # Initialize EOG acquisition (replace with your hardware)
#     eog_acq = EOGAcquisition(CFG.sample_rate, CFG.window_seconds)
    
#     # For demo: pre-generate some simulated EOG data
#     simulated_data = simulate_eog_data()
#     sim_idx = 0
    
#     print("Starting live gaze tracking...")
#     print("Press ESC to exit")
    
#     # Tracking history for smooth visualization
#     gaze_history = []
#     max_history = 20
    
#     try:
#         while True:
#             # Get EOG data (REPLACE THIS SECTION WITH YOUR ACTUAL EOG HARDWARE)
#             # For simulation, we'll use pre-generated data
#             if sim_idx >= len(simulated_data):
#                 sim_idx = 0
                
#             # Simulate adding samples to buffer
#             sample = simulated_data[sim_idx]
#             eog_acq.add_sample(sample[0], sample[1], sample[2], sample[3])
#             sim_idx += 1
            
#             # Get the current EOG buffer
#             eog_buffer = eog_acq.get_buffer()
            
#             # Preprocess and predict
#             processed_eog = preprocess_eog(eog_buffer)
#             gaze_angles = predict_gaze(model, processed_eog, device)
#             x_px, y_px = gaze_to_screen(gaze_angles, screen_w, screen_h)
            
#             # Add to history
#             gaze_history.append((x_px, y_px))
#             if len(gaze_history) > max_history:
#                 gaze_history.pop(0)
            
#             # Create display frame
#             frame = canvas.copy()
            
#             # Draw gaze history (trail effect)
#             for i, (x, y) in enumerate(gaze_history):
#                 alpha = i / len(gaze_history)  # Fade older points
#                 radius = int(5 * alpha + 2)
#                 color = (0, int(255 * alpha), 0)  # Green with fading
#                 cv2.circle(frame, (x, y), radius, color, -1)
            
#             # Draw current gaze point (brightest)
#             cv2.circle(frame, (x_px, y_px), 10, (0, 255, 255), -1)  # Yellow current point
#             cv2.circle(frame, (x_px, y_px), 12, (0, 255, 0), 2)     # Green outline
            
#             # Display coordinates
#             coord_text = f"Gaze: ({x_px}, {y_px}) | Angles: ({gaze_angles[0]:.1f}°, {gaze_angles[1]:.1f}°)"
#             cv2.putText(frame, coord_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
#                        0.7, (255, 255, 255), 2)
            
#             # Show frame
#             cv2.imshow('Live Gaze Tracking', frame)
            
#             # Control frame rate
#             key = cv2.waitKey(30)  # ~33 FPS
#             if key == 27:  # ESC key
#                 break
                
#     except KeyboardInterrupt:
#         print("Stopping...")
    
#     cv2.destroyAllWindows()

# if __name__ == "__main__":
#     main()
import cv2
import numpy as np
import torch
import torch.jit
import pandas as pd
from pathlib import Path

# Configuration
class Config:
    sample_rate = 260.0
    window_seconds = 1.0
    step_seconds = 0.25
    device = "cuda" if torch.cuda.is_available() else "cpu"

CFG = Config()

# Load model
def load_model():
    try:
        model = torch.jit.load('eog_gaze_model.ts')
        print("Loaded TorchScript model")
    except:
        # Fallback to regular model
        from improved_eog_gaze_estimation import ImprovedEOGNet
        checkpoint = torch.load('best_eog_model.pt', map_location=CFG.device)
        model = ImprovedEOGNet()
        model.load_state_dict(checkpoint['model'])
        model.to(CFG.device)
        print("Loaded PyTorch model")
    
    model.eval()
    return model

# Preprocessing functions
def butter_bandpass_filter(data, low=0.05, high=10.0, fs=260.0, order=4):
    from scipy import signal
    nyq = 0.5 * fs
    b, a = signal.butter(order, [low/nyq, high/nyq], btype='band')
    return signal.filtfilt(b, a, data, axis=0)

def preprocess_eog(eog_values):
    filtered = butter_bandpass_filter(eog_values, 0.05, 10.0, CFG.sample_rate)
    mu, std = filtered.mean(axis=0, keepdims=True), filtered.std(axis=0, keepdims=True) + 1e-8
    return (filtered - mu) / std

# Prediction function
@torch.no_grad()
def predict_gaze(model, eog_window, device):
    x = torch.from_numpy(eog_window).float().unsqueeze(0).permute(0,2,1).to(device)
    return model(x).cpu().numpy()[0]

# Gaze to screen coordinates
def gaze_to_screen(gaze_angles, screen_w=1920, screen_h=1080, dist_cm=60, fov_deg=30):
    hor, ver = gaze_angles
    hor_cm = dist_cm * np.tan(np.deg2rad(hor))
    ver_cm = dist_cm * np.tan(np.deg2rad(ver))
    cm_to_px_x = (screen_w/2) / (dist_cm * np.tan(np.deg2rad(fov_deg)))
    cm_to_px_y = (screen_h/2) / (dist_cm * np.tan(np.deg2rad(fov_deg)))
    x_px = int(screen_w/2 + hor_cm * cm_to_px_x)
    y_px = int(screen_h/2 - ver_cm * cm_to_px_y)
    return np.clip(x_px, 0, screen_w-1), np.clip(y_px, 0, screen_h-1)

# EOG Data Loader
class EOGDataLoader:
    def __init__(self, data_path, sample_rate=260.0, window_seconds=1.0, step_seconds=0.25):
        self.data_path = Path(data_path)
        self.sample_rate = sample_rate
        self.window_seconds = window_seconds
        self.step_seconds = step_seconds
        self.win_samples = int(sample_rate * window_seconds)
        self.step_samples = int(sample_rate * step_seconds)
        
        # Load and preprocess EOG data
        print(f"Loading EOG data from: {data_path}")
        eog_signal = pd.read_csv(data_path)[['E1','E2','E3','E4']].values.astype(np.float32)
        self.eog_signal_proc = preprocess_eog(eog_signal)
        
        # Create windows
        self.windows = []
        for start in range(0, len(self.eog_signal_proc) - self.win_samples + 1, self.step_samples):
            window = self.eog_signal_proc[start:start + self.win_samples]
            self.windows.append(window)
        
        self.current_idx = 0
        print(f"Loaded {len(self.windows)} windows from EOG data")
    
    def get_next_window(self):
        if self.current_idx >= len(self.windows):
            self.current_idx = 0
        window = self.windows[self.current_idx]
        self.current_idx += 1
        return window
    
    def has_more_data(self):
        return self.current_idx < len(self.windows)

def main():
    # Initialize
    print("Loading model...")
    model = load_model()
    device = torch.device(CFG.device)
    
    # ✅ USE THIS DATA PATH - Update this to your actual file path
    eog_data_path = 'G:/projects/BSP - Copy/csv/SAMPLE_1.9_Export_2.20-12.70.csv'
    eog_loader = EOGDataLoader(eog_data_path, CFG.sample_rate, CFG.window_seconds, CFG.step_seconds)
    
    # Screen setup
    screen_w, screen_h = 1920, 1080
    
    # Create fullscreen window
    cv2.namedWindow('Live Gaze Tracking', cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty('Live Gaze Tracking', cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    
    canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
    
    print("Starting live gaze tracking...")
    print("Press ESC to exit, SPACE to pause/resume")
    
    gaze_history = []
    max_history = 30
    paused = False
    
    try:
        while True:
            if not paused and eog_loader.has_more_data():
                eog_window = eog_loader.get_next_window()
                gaze_angles = predict_gaze(model, eog_window, device)
                x_px, y_px = gaze_to_screen(gaze_angles, screen_w, screen_h)
                
                gaze_history.append((x_px, y_px))
                if len(gaze_history) > max_history:
                    gaze_history.pop(0)
            
            # Create display frame
            frame = canvas.copy()
            
            # Draw gaze trail
            for i, (x, y) in enumerate(gaze_history):
                alpha = i / len(gaze_history)
                radius = int(8 * alpha + 3)
                color = (0, int(255 * alpha), int(255 * (1-alpha)))
                cv2.circle(frame, (x, y), radius, color, -1)
            
            # Draw current gaze point
            if gaze_history:
                current_x, current_y = gaze_history[-1]
                cv2.circle(frame, (current_x, current_y), 12, (0, 255, 255), -1)
                cv2.circle(frame, (current_x, current_y), 15, (0, 255, 0), 3)
                
                # Display coordinates
                coord_text = f"Gaze: ({current_x}, {current_y}) | Angles: ({gaze_angles[0]:.1f}°, {gaze_angles[1]:.1f}°)"
                cv2.putText(frame, coord_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            info_text = f"Window: {eog_loader.current_idx}/{len(eog_loader.windows)}"
            cv2.putText(frame, info_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            if paused:
                cv2.putText(frame, "PAUSED - Press SPACE to resume", (screen_w//2 - 150, 50), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
            cv2.imshow('Live Gaze Tracking', frame)
            
            key = cv2.waitKey(30)
            if key == 27:  # ESC
                break
            elif key == 32:  # SPACE
                paused = not paused
            elif key == ord('r'):  # R
                eog_loader.current_idx = 0
                gaze_history = []
                
    except KeyboardInterrupt:
        print("Stopping...")
    
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()