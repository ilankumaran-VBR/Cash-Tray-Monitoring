import cv2
import os
import time
import random
from collections import deque
from ultralytics import YOLO
import numpy as np
import threading
from queue import Queue, Empty
from cash_drawer_monitor import start_monitoring

class DrawerDetector:
    def __init__(self, model_path, output_folder="captured_frames", target_fps=4):
        self.model = YOLO(model_path)
        self.output_folder = output_folder
        self.target_fps = target_fps

        os.makedirs(self.output_folder, exist_ok=True)
        self.recordings_folder = "Recordings"
        os.makedirs(self.recordings_folder, exist_ok=True)
        self.frame_buffer = deque(maxlen=60)
        self.frame_counter = 0  

        self.captured_ids = deque(maxlen=5)

        # Track open drawer objects
        self.tracked_drawers = {}
        self.next_drawer_id = 0

        # Random number for each drawer's frames
        self.drawer_random_numbers = {}

        # Thresholds
        self.iou_threshold = 0.6
        self.max_missing_frames = 3
        self.capture_after_frames = 20  
        self.frames_after_detection = {}
        self.frames_after_counter = {} 

        self.dark_threshold = 50
        self.consecutive_bad_frames = 0
        self.max_consecutive_bad_frames = 30

        self.last_good_frame_time = time.time()
        self.connection_timeout = 30

        self.frame_queue = Queue(maxsize=30)
        self.stop_capture = threading.Event()

        self.total_frames_read = 0
        self.total_frames_processed = 0
        self.bad_frames_count = 0
        self.good_frames_count = 0

        self.fps_update_interval = 1.0 
        self.last_fps_update = time.time()
        self.frames_since_fps_update = 0
        self.current_fps = 0.0

        self.recording_active = False
        self.recording_start_time = None
        self.recording_frames = []  
        self.recording_timer = 0.0  
        self.last_timer_update = None
        self.no_drawer_frame_count = 0  
        self.drawer_detected_in_last_two_frames = [False, False]  
        self.recording_session_id = 0

    def is_new_drawer_detection(self):
        return not any(self.drawer_detected_in_last_two_frames)

    def start_recording(self):
        """Start recording session"""
        if not self.recording_active:
            self.recording_active = True
            self.recording_start_time = time.time()
            self.last_timer_update = time.time()
            self.recording_timer = 0.0
            self.no_drawer_frame_count = 0
            self.recording_session_id += 1
            print(f"\n[RECORDING] Session {self.recording_session_id} started")

    def stop_recording_and_save(self, reason=""):
        if not self.recording_active or len(self.recording_frames) == 0:
            self.recording_active = False
            self.recording_frames = []
            return

        self.recording_active = False

        # Check if recording duration is at least 15 seconds
        if self.recording_timer < 15.0:
            print(f"[RECORDING] Discarded - Duration too short ({self.recording_timer:.1f}s < 15s)")
            self.recording_frames = []
            self.recording_timer = 0.0
            return

        # Generate filename with timestamp
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        video_filename = os.path.join(
            self.recordings_folder,
            f"drawer_recording_{self.recording_session_id}_{timestamp}.mp4"
        )

        # Get frame dimensions from first frame
        height, width, _ = self.recording_frames[0].shape

        # Create video writer (MP4 codec)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_filename, fourcc, self.target_fps, (width, height))

        # Write all frames
        for frame in self.recording_frames:
            out.write(frame)

        out.release()

        duration = len(self.recording_frames) / self.target_fps
        print(f"[RECORDING] Stopped - {reason}")
        print(f"[RECORDING] Saved: {video_filename}")
        print(f"[RECORDING] Duration: {duration:.1f}s | Frames: {len(self.recording_frames)}")

        # Clear recording buffer
        self.recording_frames = []
        self.recording_timer = 0.0

    def update_recording_timer(self):
        """Update recording timer"""
        if self.recording_active and self.last_timer_update is not None:
            current_time = time.time()
            elapsed = current_time - self.last_timer_update
            self.recording_timer += elapsed
            self.last_timer_update = current_time

    def draw_timer(self, frame):
        if not self.recording_active:
            return

        # Format timer as MM:SS
        minutes = int(self.recording_timer // 60)
        seconds = int(self.recording_timer % 60)
        timer_text = f"{minutes:02d}:{seconds:02d}"

        # Get frame dimensions
        frame_height, frame_width = frame.shape[:2]

        # Text properties
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 2.0
        font_thickness = 5

        # Get text size
        (text_width, text_height), baseline = cv2.getTextSize(
            timer_text, font, font_scale, font_thickness
        )

        x = frame_width - text_width - 30
        y = 160 

        overlay = frame.copy()
        padding = 15
        cv2.rectangle(
            overlay,
            (x - padding, y - text_height - padding),
            (x + text_width + padding, y + padding),
            (0, 0, 0),
            -1
        )
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        cv2.putText(
            frame,
            timer_text,
            (x, y),
            font,
            font_scale,
            (0, 0, 255),  # Red color (BGR)
            font_thickness
        )
        rec_text = "REC"
        rec_x = x - 120
        cv2.circle(frame, (rec_x, y - text_height // 2), 12, (0, 0, 255), -1)
        cv2.putText(
            frame,
            rec_text,
            (rec_x + 20, y),
            font,
            1.0,
            (0, 0, 255),
            3
        )
        
    def analyze_image_quality(self, frame):
        if frame is None or frame.size == 0:
            return True, {}
        
        try:
            # Convert to grayscale for edge detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Calculate edge density using Laplacian (high for detailed images)
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            edge_variance = laplacian.var()
            
            # Convert to HSV for better saturation analysis
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)
            
            # Detect very dark pixels (near black)
            dark_mask = v < self.dark_threshold
            dark_pixels = np.sum(dark_mask)
            
            # Detect low saturation pixels (grayish)
            low_sat_mask = s < 30
            low_sat_pixels = np.sum(low_sat_mask)

            mid_brightness_mask = (v >= self.dark_threshold) & (v < 200)
            mid_brightness_pixels = np.sum(mid_brightness_mask)
            total_pixels = frame.shape[0] * frame.shape[1]
            dark_percent = (dark_pixels / total_pixels) * 100
            low_sat_percent = (low_sat_pixels / total_pixels) * 100
            mid_brightness_percent = (mid_brightness_pixels / total_pixels) * 100
            non_dark_mask = v >= self.dark_threshold
            if np.sum(non_dark_mask) > 0:
                avg_saturation = np.mean(s[non_dark_mask])
            else:
                avg_saturation = 0
            is_poor = (
                (dark_percent < 10) or 
                (dark_percent > 30) or 
                (low_sat_percent > 75) or 
                (avg_saturation < 25) or 
                (edge_variance < 300)
            )
            
            metrics = {
                'dark_percent': dark_percent,
                'low_sat_percent': low_sat_percent,
                'avg_saturation': avg_saturation,
                'mid_brightness_percent': mid_brightness_percent,
                'edge_variance': edge_variance
            }
            
            return is_poor, metrics
            
        except Exception as e:
            print(f"[ERROR] Quality analysis failed: {e}")
            return True, {}
    
    def capture_frames_thread(self, cap, frame_interval):
        frame_count = 0
        consecutive_read_failures = 0
        max_read_failures = 100  
        
        while not self.stop_capture.is_set():
            ret, frame = cap.read()
            self.total_frames_read += 1
            
            if not ret:
                consecutive_read_failures += 1
                if consecutive_read_failures >= max_read_failures:
                    print(f"\n[WARNING] Too many consecutive read failures ({consecutive_read_failures})")
                    break
                time.sleep(0.05)  
                continue
            
            consecutive_read_failures = 0
            
            if frame_count % frame_interval == 0:
                is_poor, metrics = self.analyze_image_quality(frame)
                
                if not is_poor:
                    try:
                        self.frame_queue.put(frame.copy(), timeout=0.1)
                        self.consecutive_bad_frames = 0
                        self.last_good_frame_time = time.time()
                        self.good_frames_count += 1
                    except:
                        pass 
                else:
                    self.bad_frames_count += 1
                    self.consecutive_bad_frames += 1
                    
                    if self.bad_frames_count % 10 == 1:
                        print(f"[BAD FRAME] Dark: {metrics.get('dark_percent', 0):.1f}% | "
                              f"LowSat: {metrics.get('low_sat_percent', 0):.1f}% | "
                              f"AvgSat: {metrics.get('avg_saturation', 0):.1f} | "
                              f"EdgeVar: {metrics.get('edge_variance', 0):.1f}")
                    
                    if self.consecutive_bad_frames >= self.max_consecutive_bad_frames:
                        print(f"\n[WARNING] Too many consecutive bad frames ({self.consecutive_bad_frames})")
                        break
            
            frame_count += 1
        
        print("[INFO] Frame capture thread stopped")
    
    def calculate_iou(self, box1, box2):
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def match_drawer(self, bbox):
        best_match_id = None
        best_iou = 0.0
        
        for drawer_id, drawer_info in self.tracked_drawers.items():
            iou = self.calculate_iou(bbox, drawer_info['bbox'])
            if iou > best_iou and iou >= self.iou_threshold:
                best_iou = iou
                best_match_id = drawer_id
        
        if best_match_id is not None:
            self.tracked_drawers[best_match_id]['bbox'] = bbox
            self.tracked_drawers[best_match_id]['missing_frames'] = 0
            return best_match_id
        else:
            new_id = self.next_drawer_id
            self.next_drawer_id += 1
            self.tracked_drawers[new_id] = {'bbox': bbox, 'missing_frames': 0}
            return new_id
    
    def update_missing_drawers(self, detected_ids):
        to_remove = []
        for drawer_id in self.tracked_drawers:
            if drawer_id not in detected_ids:
                self.tracked_drawers[drawer_id]['missing_frames'] += 1
                if self.tracked_drawers[drawer_id]['missing_frames'] > self.max_missing_frames:
                    to_remove.append(drawer_id)
        
        for drawer_id in to_remove:
            del self.tracked_drawers[drawer_id]
            if drawer_id in self.frames_after_detection:
                del self.frames_after_detection[drawer_id]
            if drawer_id in self.frames_after_counter:
                del self.frames_after_counter[drawer_id]
    
    def save_frames(self, drawer_id, trigger_frame_counter):
        if drawer_id in self.captured_ids:
            return
        
        random_num = random.randint(1000, 9999)
        self.drawer_random_numbers[drawer_id] = random_num
        self.frames_after_detection[drawer_id] = []
        self.frames_after_counter[drawer_id] = trigger_frame_counter
        
        saved_count = 0
        buffer_list = list(self.frame_buffer)
        for i in range(len(buffer_list) - 1, -1, -4):
            if saved_count >= 15:
                break
            frame_idx = -(saved_count + 1)  
            filename = os.path.join(self.output_folder, 
                                  f"drawer_{drawer_id}_{random_num}_frame_{frame_idx}.jpg")
            cv2.imwrite(filename, buffer_list[i])
            saved_count += 1
        
        print(f"[CAPTURE] Drawer ID: {drawer_id} | Random: {random_num} | {saved_count} frames saved (every 4th frame)")
    
    def save_after_detection_frame(self, frame, drawer_id, current_frame_counter):
        if drawer_id not in self.frames_after_counter:
            return
        
        trigger_counter = self.frames_after_counter[drawer_id]
        frames_since_trigger = current_frame_counter - trigger_counter
        
        if frames_since_trigger % 4 == 0 and frames_since_trigger <= self.capture_after_frames:
            random_num = self.drawer_random_numbers.get(drawer_id, 0)
            save_index = frames_since_trigger // 4  # 0, 1, 2, 3, 4 (5 frames total)
            filename = os.path.join(self.output_folder, 
                                  f"drawer_{drawer_id}_{random_num}_frame_{save_index}.jpg")
            cv2.imwrite(filename, frame)
            self.frames_after_detection[drawer_id].append(save_index)

    def reset_tracking(self):
        self.frame_buffer.clear()
        self.tracked_drawers.clear()
        self.frames_after_detection.clear()
        self.frames_after_counter.clear()
        self.drawer_random_numbers.clear()
        self.consecutive_bad_frames = 0
        self.bad_frames_count = 0
        self.good_frames_count = 0
        self.frame_counter = 0
        self.current_fps = 0.0
        self.frames_since_fps_update = 0
        self.last_fps_update = time.time()
        self.recording_active = False
        self.recording_start_time = None
        self.recording_frames = []
        self.recording_timer = 0.0
        self.last_timer_update = None
        self.no_drawer_frame_count = 0
        self.drawer_detected_in_last_two_frames = [False, False]

        while not self.frame_queue.empty():
            try:
                self.frame_queue.get_nowait()
            except Empty:
                break
    
    def resize_for_display(self, frame, max_size=800):
        height, width = frame.shape[:2]
        
        if height <= max_size and width <= max_size:
            return frame
        
        if height > width:
            scale = max_size / height
        else:
            scale = max_size / width
        
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        return cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)
    
    def connect_rtsp(self, rtsp_url, timeout_seconds=180):
        print(f"[CONNECTING] RTSP stream: {rtsp_url}")
        print(f"[TIMEOUT] Will retry for {timeout_seconds} seconds")
        start_time = time.time()
        attempt = 1
        
        while (time.time() - start_time) < timeout_seconds:
            elapsed = time.time() - start_time
            remaining = timeout_seconds - elapsed
            print(f"[ATTEMPT {attempt}] Connecting... ({remaining:.0f}s remaining)")
            
            cap = cv2.VideoCapture(rtsp_url)
            
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 3)
            
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    print(f"[SUCCESS] Connected to RTSP stream!")
                    print(f"[INFO] Frame size: {frame.shape}")
                    return cap
                else:
                    print(f"[WARNING] Failed to read initial frame, retrying...")
                    cap.release()
            else:
                print(f"[WARNING] Failed to open stream")
            
            elapsed = time.time() - start_time
            remaining = timeout_seconds - elapsed
            
            if remaining > 0:
                wait_time = min(3, remaining)  # Shorter wait time
                time.sleep(wait_time)
                attempt += 1
            else:
                break
        
        print(f"[FAILED] Could not connect after {timeout_seconds}s")
        return None
    
    def process_rtsp_stream(self, rtsp_url, connection_timeout=180):
        session_number = 0
        
        while True:
            session_number += 1
            print(f"\n{'='*60}")
            print(f"SESSION {session_number}")
            print(f"{'='*60}")
            
            cap = self.connect_rtsp(rtsp_url, connection_timeout)
            
            if cap is None:
                print(f"\n[CRITICAL] Failed to connect within {connection_timeout}s")
                print("[EXIT] Closing application...")
                return
            
            # Get video properties
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            if video_fps == 0 or video_fps > 60:
                video_fps = 25  # Default FPS
            
            frame_interval = max(1, int(video_fps / self.target_fps))
            
            print(f"\n{'='*60}")
            print(f"PROCESSING RTSP STREAM")
            print(f"Stream FPS: {video_fps}")
            print(f"Processing interval: every {frame_interval} frame(s) (~{self.target_fps} FPS)")
            print(f"Saving Strategy: Every 4th PROCESSED frame")
            print(f"Before Detection: 15 frames (60 processed frames span)")
            print(f"After Detection: 5 frames (20 processed frames span)")
            print(f"Image Quality Filtering: ENABLED")
            print(f"Press 'q' to quit")
            print(f"{'='*60}\n")
            
            # Reset tracking for new connection
            self.reset_tracking()
            self.stop_capture.clear()
            self.last_good_frame_time = time.time()
            
            # Start frame capture thread
            capture_thread = threading.Thread(
                target=self.capture_frames_thread,
                args=(cap, frame_interval),
                daemon=True
            )
            capture_thread.start()
            
            processed_count = 0
            frames_since_last_display = 0
            last_status_time = time.time()
            user_quit = False
            
            # Processing loop
            try:
                while True:
                    if time.time() - self.last_good_frame_time > self.connection_timeout:
                        print(f"\n[TIMEOUT] No good frames for {self.connection_timeout}s")
                        break
                    
                    if self.consecutive_bad_frames >= self.max_consecutive_bad_frames:
                        print(f"\n[WARNING] Too many consecutive bad frames: {self.consecutive_bad_frames}")
                        break
                    
                    try:
                        frame = self.frame_queue.get(timeout=2.0)
                    except Empty:
                        if time.time() - last_status_time > 5:
                            print(f"[WAITING] No frames in queue... (Bad: {self.bad_frames_count} | Good: {self.good_frames_count})")
                            last_status_time = time.time()
                        continue
                    
                    self.frame_counter += 1
                    self.frame_buffer.append(frame.copy())
                    
                    try:
                        results = self.model(frame, verbose=False)
                    except Exception as e:
                        print(f"[ERROR] YOLO detection failed: {e}")
                        continue
                    
                    detected_drawer_ids = []
                    display_frame = frame.copy()

                    drawer_detected_this_frame = False

                    for result in results:
                        boxes = result.boxes
                        for box in boxes:
                            cls = int(box.cls[0])
                            conf = float(box.conf[0])

                            if cls == 1:
                                drawer_detected_this_frame = True
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                bbox = [x1, y1, x2, y2]

                                if self.is_new_drawer_detection():
                                    drawer_id = self.match_drawer(bbox)
                                    detected_drawer_ids.append(drawer_id)

                                    if not self.recording_active:
                                        self.start_recording()

                                    self.no_drawer_frame_count = 0

                                    if drawer_id not in self.captured_ids and drawer_id not in self.frames_after_detection:
                                        self.save_frames(drawer_id, self.frame_counter)
                                else:
                                    drawer_id = self.match_drawer(bbox)
                                    detected_drawer_ids.append(drawer_id)
                                    self.no_drawer_frame_count = 0

                                cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
                                label = f"Open Drawer (ID: {drawer_id})"
                                cv2.putText(display_frame, label, (x1, y1 - 15),
                                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

                    self.drawer_detected_in_last_two_frames.pop(0)
                    self.drawer_detected_in_last_two_frames.append(drawer_detected_this_frame)

                    if not drawer_detected_this_frame:
                        self.no_drawer_frame_count += 1

                        if self.no_drawer_frame_count >= 2 and self.recording_active:
                            self.stop_recording_and_save("No drawer detected for 2 frames")

                    # Update recording timer
                    if self.recording_active:
                        self.update_recording_timer()
                        self.recording_frames.append(frame.copy())
                        if self.recording_timer >= 60:
                            self.stop_recording_and_save("Maximum duration (60s) reached")

                        self.draw_timer(display_frame)

                    self.update_missing_drawers(detected_drawer_ids)

                    completed_captures = []
                    for drawer_id in list(self.frames_after_detection.keys()):
                        self.save_after_detection_frame(frame, drawer_id, self.frame_counter)

                        if len(self.frames_after_detection[drawer_id]) >= 5:
                            completed_captures.append(drawer_id)

                    for drawer_id in completed_captures:
                        self.captured_ids.append(drawer_id)
                        total_saved = 15 + len(self.frames_after_detection[drawer_id])
                        del self.frames_after_detection[drawer_id]
                        del self.frames_after_counter[drawer_id]
                        print(f"[COMPLETE] Drawer ID: {drawer_id} | Total: {total_saved} frames")
                    
                    self.frames_since_fps_update += 1
                    current_time = time.time()
                    elapsed_since_fps_update = current_time - self.last_fps_update
                    
                    if elapsed_since_fps_update >= self.fps_update_interval:
                        self.current_fps = self.frames_since_fps_update / elapsed_since_fps_update
                        self.frames_since_fps_update = 0
                        self.last_fps_update = current_time
                    
                    frame_height, frame_width = display_frame.shape[:2]
                    
                    overlay = display_frame.copy()
                    cv2.rectangle(overlay, (5, 5), (900, 280), (0, 0, 0), -1)
                    cv2.addWeighted(overlay, 0.6, display_frame, 0.4, 0, display_frame)
                    
                    fps_text = f"FPS: {self.current_fps:.1f}"
                    fps_text_size = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 4)[0]
                    fps_x = frame_width - fps_text_size[0] - 30
                    fps_y = 60
                    
                    overlay2 = display_frame.copy()
                    cv2.rectangle(overlay2, (fps_x - 20, 10), (frame_width - 10, 90), (0, 0, 0), -1)
                    cv2.addWeighted(overlay2, 0.6, display_frame, 0.4, 0, display_frame)
                    
                    cv2.putText(display_frame, "RTSP STREAM - LIVE", (15, 70),
                              cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 5)
                    cv2.putText(display_frame, f"Processed: {processed_count} | Captured: {len(self.captured_ids)}", 
                              (15, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 4)
                    cv2.putText(display_frame, f"Good: {self.good_frames_count} | Bad: {self.bad_frames_count}", 
                              (15, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 4)
                    
                    cv2.putText(display_frame, fps_text, (fps_x, fps_y),
                              cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 4)
                    
                    frames_since_last_display += 1
                    if frames_since_last_display >= 2:
                        display_frame_resized = self.resize_for_display(display_frame, max_size=800)
                        cv2.imshow('Drawer Detection', display_frame_resized)
                        frames_since_last_display = 0
                    
                    processed_count += 1
                    self.total_frames_processed += 1
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        print("\n[STOPPED] User requested stop")
                        user_quit = True
                        break
            
            except KeyboardInterrupt:
                print("\n[INTERRUPTED] Keyboard interrupt received")
                user_quit = True
            
            except Exception as e:
                print(f"\n[ERROR] Unexpected error: {e}")
            
            finally:
                self.stop_capture.set()
                cap.release()
                cv2.destroyAllWindows()
                
                if capture_thread.is_alive():
                    capture_thread.join(timeout=2)
                
                print(f"\n[SESSION END]")
                print(f"Frames processed: {processed_count}")
                print(f"Good quality frames: {self.good_frames_count}")
                print(f"Bad quality frames (skipped): {self.bad_frames_count}")
                print(f"Quality ratio: {self.good_frames_count/(self.good_frames_count+self.bad_frames_count)*100:.1f}% good")
                print(f"Drawers captured: {len(self.captured_ids)}")
            
            if user_quit:
                print("\n[EXIT] Application closed by user")
                return
            
            print(f"\n[RECONNECTING] Connection lost, attempting to reconnect...")
            print(f"[INFO] Will try for {connection_timeout} seconds...")
            time.sleep(2)


if __name__ == "__main__":
    import threading

    MODEL_PATH = "model"
    RTSP_URL = "rtsp://admin:xxxx@xxx.xxx.xxx.xxx:554/streaming/Channels/1701"
    CONNECTION_TIMEOUT = 180  
    RECORDINGS_FOLDER = "Recordings"

    MASTER_PASSWORD = "VBR2024"

    print("=" * 60)
    print("CASH DRAWER DETECTION & MONITORING SYSTEM")
    print("=" * 60)

    detector = DrawerDetector(
        model_path=MODEL_PATH,
        output_folder="captured_frames",
        target_fps=4
    )

    print("\n[STARTING] Cash Drawer Detection System")
    print(f"[CONFIG] Model: {MODEL_PATH}")
    print(f"[CONFIG] Target FPS: {detector.target_fps}")
    print(f"[CONFIG] Saving Strategy: Every 4th processed frame")
    print(f"[CONFIG] Time Coverage: ~15 seconds before, ~5 seconds after (at 4 FPS)")
    print(f"[CONFIG] Image Quality Filtering: ENABLED")
    print(f"[CONFIG] Dark Threshold: {detector.dark_threshold}")
    print(f"[CONFIG] Connection timeout: {CONNECTION_TIMEOUT}s (3 minutes)")
    print(f"[CONFIG] Auto-reconnect: Enabled")
    print(f"[CONFIG] Recordings folder: {RECORDINGS_FOLDER}")

    email_monitor = None
    email_monitor_thread = None

    try:
        print("\n" + "=" * 60)
        print("STARTING EMAIL MONITORING SYSTEM")
        print("=" * 60)

        try:
            import cash_drawer_monitor

            email_config = cash_drawer_monitor.get_email_config(
                master_password=MASTER_PASSWORD,
                recipients_file='email_names.txt',
                credentials_file='secure_credentials.enc'
            )

            if email_config:
                print(f"[EMAIL] Configuration loaded successfully")
                print(f"[EMAIL] Sender: {email_config['sender_email']}")
                print(f"[EMAIL] Recipients: {len(email_config['recipients'])} recipient(s)")

                email_monitor = cash_drawer_monitor.VideoMonitor(
                    watch_folder=RECORDINGS_FOLDER,
                    email_config=email_config
                )

                def run_email_monitor():
                    try:
                        email_monitor.run_continuous()
                    except Exception as e:
                        print(f"[EMAIL ERROR] Monitoring thread error: {e}")


                email_monitor_thread = threading.Thread(
                    target=run_email_monitor,
                    daemon=True,
                    name="EmailMonitorThread"
                )
                email_monitor_thread.start()
                print("[EMAIL] Monitoring thread started successfully")

            else:
                print("[EMAIL WARNING] Could not load email configuration")
                print("[EMAIL WARNING] Video recording will continue without email alerts")
                print("[EMAIL INFO] To setup email alerts:")
                print("[EMAIL INFO] 1. Run: python cash_drawer_monitor.py")
                print("[EMAIL INFO] 2. Follow the credential setup process")

        except ImportError:
            print("[EMAIL WARNING] cash_drawer_monitor.py not found")
            print("[EMAIL WARNING] Video recording will continue without email alerts")
            print("[EMAIL INFO] Place cash_drawer_monitor.py in the same directory to enable email alerts")

        except Exception as e:
            print(f"[EMAIL ERROR] Failed to start email monitoring: {e}")
            print("[EMAIL WARNING] Video recording will continue without email alerts")

    except Exception as e:
        print(f"[EMAIL ERROR] Email monitoring setup failed: {e}")
        print("[EMAIL WARNING] Continuing without email alerts")

    print("\n" + "=" * 60)
    print("STARTING DRAWER DETECTION")
    print("=" * 60)

    try:
        detector.process_rtsp_stream(RTSP_URL, connection_timeout=CONNECTION_TIMEOUT)
    except KeyboardInterrupt:
        print("\n[INTERRUPT] Keyboard interrupt received")
    except Exception as e:
        print(f"\n[CRITICAL ERROR] {e}")
    finally:
        print("\n[CLEANUP] Shutting down system...")

        if email_monitor:
            try:
                email_monitor.stop_monitoring()
                print("[EMAIL] Monitoring stopped")
            except:
                pass

        if email_monitor_thread and email_monitor_thread.is_alive():
            print("[EMAIL] Waiting for email thread to finish...")
            email_monitor_thread.join(timeout=5)

    print("\n[EXIT] Application terminated")