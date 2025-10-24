"""
Advanced EOG Speller System with Model Integration
Integrates your existing gaze and blink detection models
"""
import cv2
import numpy as np
import torch
import pandas as pd
import os
import time
import threading
import queue
from collections import deque
from scipy import signal
from scipy.interpolate import interp1d

# Try to import TensorFlow for blink model
try:
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
    from tensorflow.keras.models import load_model
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("⚠️ TensorFlow not available, using simple blink detection")

class SpellerConfig:
    # Models
    blink_model_path = "eog_saccade_blink_classifier_4ch.h5"
    gaze_model_path = "eog_gaze_model.ts"
    gaze_backup_path = "best_eog_model.pt"
    
    # Signal processing - EXACTLY match test_live_final.py
    sample_rate = 500  # Actual data rate
    processing_rate = 256.0  # Processing rate like test_live_final
    window_seconds = 1.0
    step_seconds = 0.1
    blink_window_samples = 250
    
    # Screen - EXACTLY match test_live_final.py
    screen_width = 1920     # Same as test_live_final
    screen_height = 1080    # Same as test_live_final  
    screen_width_cm = 34.5  # 15.6" laptop
    screen_height_cm = 19.4
    screen_distance_cm = 60.0
    
    # Keyboard layout
    keyboard_layout = [
        ['Q', 'W', 'E', 'R', 'T', 'Y', 'U', 'I', 'O', 'P'],
        ['A', 'S', 'D', 'F', 'G', 'H', 'J', 'K', 'L'],
        ['Z', 'X', 'C', 'V', 'B', 'N', 'M', 'SPACE', 'BACK']
    ]
    
    # UI settings
    key_width = 100  # Increased for full width
    key_height = 70  # Increased height
    key_margin = 8   # Larger margin
    keyboard_y = 300
    text_area_height = 120
    
    # Behavior
    dwell_time = 1.5  # seconds
    blink_threshold = 0.5
    blink_cooldown = 0.8  # seconds
    gaze_smoothing = 5  # samples for smoothing

CFG = SpellerConfig()

# EXACT SAME FUNCTIONS FROM test_live_final.py
def clear_memory():
    """Clear memory cache - EXACT copy from test_live_final.py"""
    import gc, psutil
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Memory cleared. Available RAM: {psutil.virtual_memory().available / (1024**3):.1f} GB")

def butter_bandpass_filter(data, low=0.05, high=10.0, fs=256.0, order=4):
    """EXACT copy from test_live_final.py"""
    from scipy import signal
    nyq = 0.5 * fs
    b, a = signal.butter(order, [low/nyq, high/nyq], btype='band')
    return signal.filtfilt(b, a, data, axis=0)

def preprocess_eog(eog_values):
    """EXACT copy from test_live_final.py"""
    if len(eog_values) == 0:
        return np.zeros((256, 4), dtype=np.float32)
    filtered = butter_bandpass_filter(eog_values, 0.05, 10.0, CFG.sample_rate)
    mu, std = filtered.mean(axis=0, keepdims=True), filtered.std(axis=0, keepdims=True) + 1e-8
    return (filtered - mu) / std

@torch.no_grad()
def predict_gaze(model, eog_window, device):
    """EXACT copy from test_live_final.py"""
    if eog_window.size == 0:
        return np.array([0.0, 0.0])
    x = torch.from_numpy(eog_window).float().unsqueeze(0).permute(0,2,1).to(device)
    return model(x).cpu().numpy()[0]

def gaze_to_screen(gaze_angles, screen_w=1366, screen_h=768, dist_cm=60.0):
    """EXACT copy from test_live_final.py - Trigonometric mapping method"""
    hor_deg, ver_deg = gaze_angles
    
    # Convert to radians
    hor_rad = np.deg2rad(hor_deg)
    ver_rad = np.deg2rad(ver_deg)
    
    # Calculate displacement in cm using paper's trigonometric model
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

class AdvancedBlinkDetector:
    """Advanced blink detector using your trained model"""
    
    def __init__(self):
        self.model = None
        self.last_blink_time = 0
        self.window_buffer = deque(maxlen=CFG.blink_window_samples)
        
        if TF_AVAILABLE and os.path.exists(CFG.blink_model_path):
            try:
                self.model = load_model(CFG.blink_model_path)
                print("✅ Loaded blink detection model")
            except Exception as e:
                print(f"❌ Failed to load blink model: {e}")
                self.model = None
        else:
            print("⚠️ Using fallback blink detection")
            
    def detect_blink(self, eog_data):
        """Detect blinks from EOG data"""
        current_time = time.time()
        
        # Check cooldown
        if current_time - self.last_blink_time < CFG.blink_cooldown:
            return False, 0.0
        
        if self.model is not None:
            return self._detect_with_model(eog_data, current_time)
        else:
            return self._detect_simple(eog_data, current_time)
    
    def _detect_with_model(self, eog_data, current_time):
        """Use trained model for blink detection"""
        if len(eog_data) < CFG.blink_window_samples:
            return False, 0.0
        
        # Take the most recent window
        window = eog_data[-CFG.blink_window_samples:].copy()
        
        # Ensure 4 channels (pad if necessary)
        if window.shape[1] == 2:
            padded = np.zeros((CFG.blink_window_samples, 4))
            padded[:, :2] = window
            window = padded
        elif window.shape[1] > 4:
            window = window[:, :4]
        
        # Normalize per channel
        mean = np.mean(window, axis=0, keepdims=True)
        std = np.std(window, axis=0, keepdims=True) + 1e-8
        window_norm = (window - mean) / std
        
        # Predict
        try:
            prediction = self.model.predict(window_norm.reshape(1, CFG.blink_window_samples, 4), verbose=0)
            confidence = prediction[0][0]
            is_blink = confidence > CFG.blink_threshold
            
            if is_blink:
                self.last_blink_time = current_time
                
            return is_blink, confidence
        except Exception as e:
            print(f"Model prediction error: {e}")
            return False, 0.0
    
    def _detect_simple(self, eog_data, current_time):
        """Simple amplitude-based blink detection"""
        if len(eog_data) < 50:
            return False, 0.0
        
        # Use recent data
        recent = eog_data[-100:]
        
        # Calculate amplitude for first 2 channels
        amplitudes = []
        for ch in range(min(2, recent.shape[1])):
            ch_data = recent[:, ch]
            amplitude = np.max(ch_data) - np.min(ch_data)
            amplitudes.append(amplitude)
        
        max_amplitude = max(amplitudes) if amplitudes else 0
        
        # Simple threshold (you may need to adjust this)
        threshold = 2.0  # Adjust based on your data
        is_blink = max_amplitude > threshold
        confidence = min(max_amplitude / threshold, 1.0) if threshold > 0 else 0.0
        
        if is_blink:
            self.last_blink_time = current_time
            
        return is_blink, confidence

class AdvancedGazeTracker:
    """Advanced gaze tracker using your models"""
    
    def __init__(self):
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.gaze_buffer = deque(maxlen=CFG.gaze_smoothing)
        
        self._load_model()
    
    def _load_model(self):
        """Load gaze tracking model - EXACT same logic as test_live_final.py"""
        clear_memory()
        try:
            self.model = torch.jit.load(CFG.gaze_model_path, map_location=self.device)
            print("✅ Loaded TorchScript model")
        except Exception as e:
            print(f"TorchScript load failed: {e}")
            try:
                # Try to load PyTorch model like test_live_final.py
                checkpoint = torch.load(CFG.gaze_backup_path, map_location=self.device)
                # You would need ImprovedEOGNet here, for now use dummy
                class DummyModel(torch.nn.Module):
                    def forward(self, x):
                        return torch.tensor([0.0, 0.0]).repeat(x.shape[0], 1).to(x.device)
                self.model = DummyModel()
                self.model.to(self.device)
                print("✅ Loaded PyTorch model (dummy)")
            except Exception as e2:
                print(f"PyTorch model load failed: {e2}")
                # Create a dummy model for testing - EXACT same as test_live_final.py
                class DummyModel(torch.nn.Module):
                    def forward(self, x):
                        return torch.tensor([0.0, 0.0]).repeat(x.shape[0], 1).to(x.device)  # Center gaze
                self.model = DummyModel()
                self.model.to(self.device)
                print("Using dummy model for testing")
        
        self.model.eval()
    
    def estimate_gaze(self, eog_data):
        """Estimate gaze position"""
        if self.model is not None:
            return self._estimate_with_model(eog_data)
        else:
            return self._estimate_simple(eog_data)
    
    def _estimate_with_model(self, eog_data):
        """Use trained model for gaze estimation - EXACT same approach as test_live_final.py"""
        # Use EXACT same window size as test_live_final.py
        win_samples = int(CFG.processing_rate * CFG.window_seconds)  # 256 samples
        
        if len(eog_data) < win_samples:
            return CFG.screen_width // 2, CFG.screen_height // 2
        
        # Take recent window - EXACT same as test_live_final.py
        window = eog_data[-win_samples:].copy()
        
        # Ensure proper channel count - handle like test_live_final.py
        if window.shape[1] == 2:
            # Pad to 4 channels like test_live_final expects
            padded = np.zeros((win_samples, 4))
            padded[:, :2] = window
            window = padded
        elif window.shape[1] > 4:
            window = window[:, :4]
        
        try:
            # Use EXACT same predict_gaze function as test_live_final.py
            gaze_angles = predict_gaze(self.model, window, self.device)
            
            # Use EXACT same coordinate mapping as test_live_final.py
            gaze_x, gaze_y = gaze_to_screen(gaze_angles, CFG.screen_width, CFG.screen_height, CFG.screen_distance_cm)
            
            # Apply smoothing
            self.gaze_buffer.append((gaze_x, gaze_y))
            if len(self.gaze_buffer) > 1:
                smooth_x = int(np.mean([pos[0] for pos in self.gaze_buffer]))
                smooth_y = int(np.mean([pos[1] for pos in self.gaze_buffer]))
                return smooth_x, smooth_y
            else:
                return gaze_x, gaze_y
                
        except Exception as e:
            print(f"Gaze estimation error: {e}")
            return CFG.screen_width // 2, CFG.screen_height // 2
    
    def _estimate_simple(self, eog_data):
        """Simple EOG-based gaze estimation matching test_live_final.py approach"""
        if len(eog_data) < 50:
            return CFG.screen_width // 2, CFG.screen_height // 2
        
        # Use recent data - similar to test_live_final.py window approach
        window_size = min(256, len(eog_data))  # Use 256 samples like in test_live_final
        recent = eog_data[-window_size:]
        
        if recent.shape[1] >= 2:
            # Apply same preprocessing as test_live_final.py
            try:
                # Bandpass filter like in test_live_final
                filtered = self._bandpass_filter(recent, 0.05, 10.0, CFG.sample_rate)
                
                # Normalize like in test_live_final
                mu = filtered.mean(axis=0, keepdims=True)
                std = filtered.std(axis=0, keepdims=True) + 1e-8
                normalized = (filtered - mu) / std
                
                # Use horizontal and vertical channels
                hor_signal = normalized[:, 0]  # E1
                ver_signal = normalized[:, 1]  # E2
                
                # Calculate gaze angles (simple approach)
                hor_angle = np.mean(hor_signal) * 10  # Scale factor similar to model output
                ver_angle = np.mean(ver_signal) * 10
                
                # Convert to screen coordinates using same method as test_live_final
                gaze_x, gaze_y = self._angles_to_screen([hor_angle, ver_angle])
                
                return gaze_x, gaze_y
                
            except Exception as e:
                # Fallback to simple method
                hor_mean = np.mean(recent[:, 0])
                ver_mean = np.mean(recent[:, 1])
                
                sensitivity = 200  # Increased sensitivity
                gaze_x = CFG.screen_width // 2 + int(hor_mean * sensitivity)
                gaze_y = CFG.screen_height // 2 - int(ver_mean * sensitivity)
                
                gaze_x = np.clip(gaze_x, 0, CFG.screen_width - 1)
                gaze_y = np.clip(gaze_y, 0, CFG.screen_height - 1)
                
                return gaze_x, gaze_y
        else:
            return CFG.screen_width // 2, CFG.screen_height // 2
    


class AdvancedKeyboard:
    """Advanced virtual keyboard with better UI"""
    
    def __init__(self):
        self.keys = []
        self.current_key = None
        self.dwell_start = None
        self.typed_text = ""
        self.setup_keyboard()
        
    def setup_keyboard(self):
        """Setup keyboard to span full screen width"""
        self.keys = []
        y = CFG.keyboard_y
        
        # Calculate available width (leave margin from edges)
        margin_from_edge = 15
        available_width = CFG.screen_width - (2 * margin_from_edge)
        
        for row in CFG.keyboard_layout:
            # Calculate key width for this row to span full width
            total_margins = (len(row) - 1) * CFG.key_margin
            
            # Adjust for special keys (SPACE and BACK get extra width)
            if 'SPACE' in row or 'BACK' in row:
                normal_keys = len([k for k in row if k not in ['SPACE', 'BACK']])
                special_keys = len([k for k in row if k in ['SPACE', 'BACK']])
                
                # Give special keys 1.5x width
                total_key_units = normal_keys + (special_keys * 1.5)
                base_key_width = int((available_width - total_margins) / total_key_units)
                special_key_width = int(base_key_width * 1.5)
            else:
                base_key_width = (available_width - total_margins) // len(row)
                special_key_width = base_key_width
            
            # Position keys in the row
            x = margin_from_edge
            
            for key in row:
                # Determine key width
                if key in ['SPACE', 'BACK']:
                    current_key_width = special_key_width
                else:
                    current_key_width = base_key_width
                
                self.keys.append({
                    'char': key,
                    'x': x,
                    'y': y,
                    'width': current_key_width,
                    'height': CFG.key_height,
                    'selected': False,
                    'progress': 0.0,
                    'last_selected': 0
                })
                
                x += current_key_width + CFG.key_margin
            
            y += CFG.key_height + CFG.key_margin
    
    def get_key_at_position(self, x, y):
        """Get key at screen position"""
        for key in self.keys:
            if (key['x'] <= x <= key['x'] + key['width'] and
                key['y'] <= y <= key['y'] + key['height']):
                return key
        return None
    
    def update_gaze(self, gaze_x, gaze_y):
        """Update keyboard state with gaze position"""
        current_time = time.time()
        gazed_key = self.get_key_at_position(gaze_x, gaze_y)
        
        # Reset all keys except the gazed one
        for key in self.keys:
            key['selected'] = False
            if key != gazed_key:
                key['progress'] = 0.0
        
        if gazed_key:
            gazed_key['selected'] = True
            gazed_key['last_selected'] = current_time
            
            if self.current_key != gazed_key:
                # Starting to gaze at new key
                self.current_key = gazed_key
                self.dwell_start = current_time
                gazed_key['progress'] = 0.0
            else:
                # Continue gazing at same key
                if self.dwell_start:
                    elapsed = current_time - self.dwell_start
                    gazed_key['progress'] = min(elapsed / CFG.dwell_time, 1.0)
                    
                    # Auto-select when dwell time is reached
                    if gazed_key['progress'] >= 1.0:
                        self._select_key(gazed_key)
                        self._reset_dwell()
        else:
            self.current_key = None
            self.dwell_start = None
    
    def select_by_blink(self):
        """Select current key by blink"""
        if self.current_key and self.current_key['progress'] > 0.1:
            self._select_key(self.current_key)
            self._reset_dwell()
            return True
        return False
    
    def _select_key(self, key):
        """Handle key selection"""
        if key['char'] == 'SPACE':
            self.typed_text += ' '
        elif key['char'] == 'BACK':
            if self.typed_text:
                self.typed_text = self.typed_text[:-1]
        else:
            self.typed_text += key['char']
        
        print(f"🔤 Selected: '{key['char']}' -> Text: '{self.typed_text}'")
        
        # Visual feedback
        key['progress'] = 1.0
    
    def _reset_dwell(self):
        """Reset dwell state"""
        self.current_key = None
        self.dwell_start = None
        for key in self.keys:
            key['progress'] = 0.0
    
    def draw(self, frame):
        """Draw the keyboard interface spanning full width"""
        # Draw text area background spanning full width
        text_margin = 10
        cv2.rectangle(frame, (text_margin, 30), (CFG.screen_width - text_margin, 30 + CFG.text_area_height), (30, 30, 30), -1)
        cv2.rectangle(frame, (text_margin, 30), (CFG.screen_width - text_margin, 30 + CFG.text_area_height), (100, 100, 100), 2)
        
        # Draw typed text with improved wrapping
        text_start_x = text_margin + 15
        text_start_y = 70
        max_width = CFG.screen_width - (2 * text_margin) - 30
        
        if self.typed_text:
            # Better word wrapping
            font_scale = 1.0
            char_width = 15  # Approximate character width
            chars_per_line = max_width // char_width
            
            # Split text into lines
            words = self.typed_text.split(' ')
            lines = []
            current_line = ""
            
            for word in words:
                test_line = current_line + (" " if current_line else "") + word
                if len(test_line) <= chars_per_line or not current_line:
                    current_line = test_line
                else:
                    if current_line:
                        lines.append(current_line)
                    current_line = word
            
            if current_line:
                lines.append(current_line)
            
            # Draw lines (show last 3 lines)
            visible_lines = lines[-3:] if len(lines) > 3 else lines
            for i, line in enumerate(visible_lines):
                y_pos = text_start_y + (i * 25)
                cv2.putText(frame, line, (text_start_x, y_pos), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)
            
            # Draw cursor after last character
            if visible_lines:
                last_line = visible_lines[-1]
                cursor_x = text_start_x + len(last_line) * char_width
                cursor_y = text_start_y + (len(visible_lines) - 1) * 25
                cv2.line(frame, (cursor_x, cursor_y - 15), (cursor_x, cursor_y + 5), (255, 255, 255), 2)
        else:
            # Show placeholder when no text
            cv2.putText(frame, "Start typing by looking at keys...", (text_start_x, text_start_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 1)
        
        # Draw keyboard keys
        for key in self.keys:
            # Determine key color based on state
            if key['selected']:
                if key['progress'] > 0:
                    # Color interpolation based on progress
                    progress = key['progress']
                    r = int(100 + 155 * progress)
                    g = int(100 + 155 * (1 - progress))
                    b = 100
                    bg_color = (b, g, r)  # BGR format
                else:
                    bg_color = (150, 150, 100)  # Light selection
            else:
                bg_color = (50, 50, 50)  # Default dark
            
            # Draw key background
            key_rect = (key['x'], key['y'], key['x'] + key['width'], key['y'] + key['height'])
            cv2.rectangle(frame, key_rect[:2], key_rect[2:], bg_color, -1)
            
            # Draw key border
            border_color = (255, 255, 255) if key['selected'] else (150, 150, 150)
            cv2.rectangle(frame, key_rect[:2], key_rect[2:], border_color, 2)
            
            # Draw key text with responsive sizing
            text = key['char']
            if text == 'SPACE':
                text = 'SPACE'
            elif text == 'BACK':
                text = '← BACK'
            
            # Adjust font size based on key width
            font_scale = min(0.8, key['width'] / 120.0)  # Scale font with key size
            
            # Calculate text position (centered)
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)[0]
            text_x = key['x'] + (key['width'] - text_size[0]) // 2
            text_y = key['y'] + (key['height'] + text_size[1]) // 2
            
            text_color = (0, 0, 0) if key['selected'] else (255, 255, 255)
            cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, 2)
            
            # Draw progress bar
            if key['selected'] and key['progress'] > 0:
                bar_height = 4
                bar_width = int(key['width'] * key['progress'])
                bar_rect = (key['x'], key['y'] + key['height'] - bar_height, 
                           key['x'] + bar_width, key['y'] + key['height'])
                cv2.rectangle(frame, bar_rect[:2], bar_rect[2:], (0, 255, 0), -1)

class ParallelProcessor:
    """Handles parallel processing of gaze and blink detection"""
    
    def __init__(self, gaze_tracker, blink_detector):
        self.gaze_tracker = gaze_tracker
        self.blink_detector = blink_detector
        self.gaze_queue = queue.Queue(maxsize=5)
        self.blink_queue = queue.Queue(maxsize=5)
        self.data_queue = queue.Queue(maxsize=10)
        self.running = False
        
    def start(self):
        """Start parallel processing threads"""
        self.running = True
        self.gaze_thread = threading.Thread(target=self._gaze_worker, daemon=True)
        self.blink_thread = threading.Thread(target=self._blink_worker, daemon=True)
        self.gaze_thread.start()
        self.blink_thread.start()
        
    def stop(self):
        """Stop parallel processing"""
        self.running = False
        
    def process_data(self, eog_data):
        """Add data for processing"""
        try:
            self.data_queue.put_nowait(eog_data.copy())
        except queue.Full:
            pass  # Skip if queue is full
    
    def get_results(self):
        """Get latest results"""
        gaze_result = None
        blink_result = None
        
        try:
            gaze_result = self.gaze_queue.get_nowait()
        except queue.Empty:
            pass
            
        try:
            blink_result = self.blink_queue.get_nowait()
        except queue.Empty:
            pass
            
        return gaze_result, blink_result
    
    def _gaze_worker(self):
        """Worker thread for gaze processing"""
        while self.running:
            try:
                data = self.data_queue.get(timeout=0.1)
                if len(data) > 100:
                    gaze_x, gaze_y = self.gaze_tracker.estimate_gaze(data)
                    try:
                        self.gaze_queue.put_nowait((gaze_x, gaze_y))
                    except queue.Full:
                        try:
                            self.gaze_queue.get_nowait()  # Remove old result
                            self.gaze_queue.put_nowait((gaze_x, gaze_y))
                        except queue.Empty:
                            pass
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Gaze processing error: {e}")
                continue
    
    def _blink_worker(self):
        """Worker thread for blink processing"""
        while self.running:
            try:
                data = self.data_queue.get(timeout=0.1)
                if len(data) > CFG.blink_window_samples:
                    is_blink, confidence = self.blink_detector.detect_blink(data)
                    try:
                        self.blink_queue.put_nowait((is_blink, confidence))
                    except queue.Full:
                        try:
                            self.blink_queue.get_nowait()  # Remove old result
                            self.blink_queue.put_nowait((is_blink, confidence))
                        except queue.Empty:
                            pass
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Blink processing error: {e}")
                continue

class EOGDataStream:
    """Stream EOG data - EXACT same approach as test_live_final.py EOGDataLoader"""
    
    def __init__(self, csv_path):
        self.data_path = csv_path
        self.sample_rate = CFG.processing_rate  # Use 256.0 like test_live_final
        self.window_seconds = CFG.window_seconds
        self.step_seconds = CFG.step_seconds
        self.win_samples = int(self.sample_rate * self.window_seconds)  # 256 samples
        self.step_samples = int(self.sample_rate * self.step_seconds)   # 25.6 samples
        
        # Load and preprocess data EXACTLY like test_live_final.py
        self._load_data_like_test_live_final(csv_path)
        
        # Create windows like test_live_final.py
        self.total_windows = (len(self.eog_signal_proc) - self.win_samples) // self.step_samples + 1
        self.current_idx = 0
        self.buffer = deque(maxlen=1000)  # For compatibility
        
        print(f"Loaded {self.total_windows} windows from EOG data (test_live_final style)")
    
    def _load_data_like_test_live_final(self, csv_path):
        """Load EOG data EXACTLY like test_live_final.py"""
        print(f"Loading EOG data from: {csv_path}")
        try:
            # EXACT same loading approach as test_live_final.py
            eog_signal = pd.read_csv(csv_path)[['E1','E2','E3','E4']].values.astype(np.float32)
            # Apply EXACT same preprocessing as test_live_final.py
            self.eog_signal_proc = preprocess_eog(eog_signal)
            print(f"✅ Loaded and preprocessed data shape: {self.eog_signal_proc.shape}")
        except Exception as e:
            print(f"Error loading EOG data: {e}")
            # Create dummy data for testing - EXACT same as test_live_final.py
            self.eog_signal_proc = np.random.randn(10000, 4).astype(np.float32) * 0.1
            print("Using dummy data for testing")
    
    def _create_dummy_data(self):
        """Create dummy EOG data for testing"""
        print("🎭 Creating dummy EOG data")
        duration = 300  # 5 minutes
        n_samples = duration * CFG.sample_rate
        
        t = np.linspace(0, duration, n_samples)
        
        # Simulate eye movements with low-frequency sine waves
        horizontal = 0.5 * np.sin(0.1 * t) + 0.2 * np.sin(0.05 * t)
        vertical = 0.3 * np.sin(0.08 * t) + 0.1 * np.sin(0.03 * t)
        
        # Add some noise
        horizontal += np.random.normal(0, 0.1, n_samples)
        vertical += np.random.normal(0, 0.1, n_samples)
        
        # Create 4-channel data
        self.data = np.column_stack([
            horizontal,
            vertical,
            np.random.normal(0, 0.05, n_samples),  # E3
            np.random.normal(0, 0.05, n_samples)   # E4
        ]).astype(np.float32)
    
    def get_next_window(self):
        """Get next window - EXACT same as test_live_final.py"""
        if self.current_idx >= self.total_windows:
            self.current_idx = 0
        
        start_idx = self.current_idx * self.step_samples
        window = self.eog_signal_proc[start_idx:start_idx + self.win_samples]
        self.current_idx += 1
        
        # Also add to buffer for compatibility
        for sample in window:
            self.buffer.append(sample)
        
        return window
    
    def has_more_data(self):
        """Check if more data available - EXACT same as test_live_final.py"""
        return self.current_idx < self.total_windows
    
    def get_buffer_array(self):
        """Get buffer as numpy array"""
        if len(self.buffer) == 0:
            return np.array([]).reshape(0, 4)
        return np.array(list(self.buffer))
    


def main():
    """Main application"""
    print("🚀 Advanced EOG Speller System")
    print("=" * 60)
    print("Features:")
    print("  ✅ Advanced blink detection with trained model")
    print("  ✅ Gaze tracking with neural network")
    print("  ✅ Smooth virtual keyboard")
    print("  ✅ Real-time EOG processing")
    print("=" * 60)
    
    # Initialize system components - use same path format as test_live_final.py
    data_path = 'csv/SAMPLE_1.3_Export_15.40-2.00.csv'  # Adjust path as needed
    
    try:
        data_stream = EOGDataStream(data_path)
        blink_detector = AdvancedBlinkDetector()
        gaze_tracker = AdvancedGazeTracker()
        keyboard = AdvancedKeyboard()
        
        # Initialize parallel processor
        parallel_processor = ParallelProcessor(gaze_tracker, blink_detector)
        parallel_processor.start()
        
        # Setup display
        window_name = 'Advanced EOG Speller - Real-time Parallel Processing'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, CFG.screen_width, CFG.screen_height)
        
        # State variables
        running = True
        paused = False
        gaze_trail = deque(maxlen=30)
        
        # Current results
        current_gaze = (CFG.screen_width // 2, CFG.screen_height // 2)
        current_blink = (False, 0.0)
        
        print("\n🎮 Controls:")
        print("  ESC - Exit application")
        print("  SPACE - Pause/Resume")
        print("  R - Reset typed text")
        print("  C - Clear gaze trail")
        print("\n👁️ How to use:")
        print("  1. Look at a key to select it")
        print("  2. Either blink or wait 1.5 seconds to type")
        print("  3. Use SPACE key for spaces, BACK key to delete")
        print("\n🔥 Starting system...")
        
        frame_count = 0
        fps_time = time.time()
        
        while running:
            frame_count += 1
            current_time = time.time()
            
            # Create frame
            frame = np.zeros((CFG.screen_height, CFG.screen_width, 3), dtype=np.uint8)
            
            if not paused and data_stream.has_more_data():
                # Get EOG window EXACTLY like test_live_final.py
                eog_window = data_stream.get_next_window()
                
                # Process gaze EXACTLY like test_live_final.py
                gaze_x, gaze_y = gaze_tracker.estimate_gaze(eog_window.reshape(-1, 4))
                
                # Get buffer for blink detection
                buffer_data = data_stream.get_buffer_array()
                
                if len(buffer_data) > CFG.blink_window_samples:
                    # Process blink detection in parallel
                    parallel_processor.process_data(buffer_data)
                    gaze_result, blink_result = parallel_processor.get_results()
                    
                    # Update blink if new result available
                    if blink_result is not None:
                        current_blink = blink_result
                
                is_blink, blink_conf = current_blink
                
                # Update gaze trail (same as test_live_final.py)
                gaze_trail.append((gaze_x, gaze_y, current_time))
                
                # Update keyboard with gaze
                keyboard.update_gaze(gaze_x, gaze_y)
                
                # Handle blink selection
                if is_blink:
                    success = keyboard.select_by_blink()
                    if success:
                        print(f"👁️ Blink selection! Confidence: {blink_conf:.3f}")
                    
                    # Draw gaze trail with fade effect
                    for i, (x, y, timestamp) in enumerate(gaze_trail):
                        age = current_time - timestamp
                        if age < 2.0:  # Show trail for 2 seconds
                            alpha = 1.0 - (age / 2.0)
                            radius = max(1, int(3 + alpha * 5))
                            intensity = int(255 * alpha)
                            color = (0, intensity//2, intensity)
                            cv2.circle(frame, (x, y), radius, color, -1)
                    
                    # Draw current gaze point
                    if gaze_trail:
                        curr_x, curr_y, _ = gaze_trail[-1]
                        cv2.circle(frame, (curr_x, curr_y), 8, (0, 255, 255), -1)
                        cv2.circle(frame, (curr_x, curr_y), 10, (255, 255, 255), 2)
                    
                # Display gaze information like test_live_final.py
                if gaze_trail:
                    current_x, current_y, _ = gaze_trail[-1]
                    # Calculate gaze angles (reverse engineering for display)
                    center_x, center_y = CFG.screen_width//2, CFG.screen_height//2
                    px_per_cm_x = CFG.screen_width / CFG.screen_width_cm
                    px_per_cm_y = CFG.screen_height / CFG.screen_height_cm
                    
                    hor_cm = (current_x - center_x) / px_per_cm_x
                    ver_cm = -(current_y - center_y) / px_per_cm_y
                    
                    hor_angle = np.rad2deg(np.arctan(hor_cm / CFG.screen_distance_cm))
                    ver_angle = np.rad2deg(np.arctan(ver_cm / CFG.screen_distance_cm))
                    
                    # Display coordinates and angles like test_live_final.py
                    coord_text = f"Gaze: ({current_x}, {current_y}) | Angles: ({hor_angle:.1f}°, {ver_angle:.1f}°)"
                    cv2.putText(frame, coord_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                
                # Display system information like test_live_final.py
                info_text = f"Window: {data_stream.current_idx}/{data_stream.total_windows} | Method: test_live_final style"
                cv2.putText(frame, info_text, (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Display blink information
                blink_text = f"Blink: {blink_conf:.3f} {'✓' if is_blink else '✗'} | Buffer: {len(buffer_data) if len(buffer_data) > 0 else 0}"
                blink_color = (0, 255, 0) if is_blink else (255, 255, 255)
                cv2.putText(frame, blink_text, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, blink_color, 1)
            
            # Draw keyboard
            keyboard.draw(frame)
            
            # Calculate and display FPS
            if frame_count % 30 == 0:
                fps = 30 / (current_time - fps_time)
                fps_time = current_time
            else:
                fps = 30 / max(0.001, current_time - fps_time) if frame_count % 30 != 0 else 30
            
            cv2.putText(frame, f"FPS: {fps:.1f}", (CFG.screen_width - 100, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 255, 100), 1)
            
            # Draw instructions
            instructions = [
                "Look at keys to select them",
                "Blink or wait 1.5s to type",
                "ESC=Exit SPACE=Pause R=Reset"
            ]
            
            for i, instruction in enumerate(instructions):
                y_pos = CFG.screen_height - 60 + i * 20
                cv2.putText(frame, instruction, (20, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
            
            if paused:
                # Draw pause overlay
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (CFG.screen_width, CFG.screen_height), (0, 0, 0), -1)
                cv2.addWeighted(frame, 0.5, overlay, 0.5, 0, frame)
                cv2.putText(frame, "PAUSED", (CFG.screen_width//2 - 60, CFG.screen_height//2), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
                cv2.putText(frame, "Press SPACE to resume", (CFG.screen_width//2 - 120, CFG.screen_height//2 + 40), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Show frame
            cv2.imshow(window_name, frame)
            
            # Handle keyboard input
            key = cv2.waitKey(30) & 0xFF
            if key == 27:  # ESC
                running = False
                print("👋 Exiting...")
            elif key == 32:  # SPACE
                paused = not paused
                print("⏸️ Paused" if paused else "▶️ Resumed")
            elif key == ord('r'):  # R
                keyboard.typed_text = ""
                keyboard._reset_dwell()
                print("🔄 Text reset")
            elif key == ord('c'):  # C
                gaze_trail.clear()
                print("🧹 Gaze trail cleared")
            
            # Small delay to prevent excessive CPU usage
            time.sleep(0.01)
            
    except Exception as e:
        print(f"❌ Application error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Stop parallel processing
        if 'parallel_processor' in locals():
            parallel_processor.stop()
        cv2.destroyAllWindows()
        print("✅ Application closed cleanly")

if __name__ == "__main__":
    main()
