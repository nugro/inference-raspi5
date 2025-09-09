#!/usr/bin/env python
"""
Raspberry Pi Live Image Inference
Author: EdgeImpulse, Inc & Nugro Isworo.
Updated: Nov 30, 2024
License: Apache-2.0 (apache.org/licenses/LICENSE-2.0)
"""

# 1. IMPORTS
import os, sys, time
import cv2, json
import threading
import queue
import signal
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from evdev import InputDevice, categorize, ecodes

import gpiod
from picamera2 import Picamera2, libcamera
from edge_impulse_linux.image import ImageImpulseRunner

# 2. GLOBAL CONFIGURATION
# Model and Camera Settings
model_file = "model_140_32.eim"
rotation = 0                                # Camera rotation (0, 90, 180, or 270)
cam_format = "RGB888"

img_width, img_height = 640, 480           # Resize dimensions for inference
scale_factor = 1                          # Scaling factor for camera resolution
res_width = img_width * scale_factor        # Resolution width
res_height = img_height * scale_factor      # Resolution height
allowed_labels = {"mata_terpejam"} #Allowed labels

# Replace with the correct event device for your power button
power_button_device = '/dev/input/event0'
running = True  # for control main loop

# Paths for Outputs
bounding_boxes_file = "model_140_32.json"
cropped_images_folder = "model_140_32"
alert_log_file = "alert_log.json"

if not os.path.exists(cropped_images_folder):
    os.makedirs(cropped_images_folder)

# GPIO Settings
led_pin = 17
buzzer_pin = 27

# PERCLOS Thresholds
frames_interval = 30
perclos_threshold_alert = 50  # Percentage threshold for drowsiness alert
perclos_threshold_log = 50  # Percentage threshold for drowsiness log

# The ImpulseRunner module will attempt to load files relative to its location,
# so we make it load files relative to this program instead
dir_path = os.path.dirname(os.path.realpath(__file__))
model_path = os.path.join(dir_path, model_file)

# Queue global variables
image_queue = queue.Queue(maxsize=50)
bounding_box_queue = queue.Queue(maxsize=50)
executor = ThreadPoolExecutor(max_workers=10)
bounding_box_batch = []
image_batch = []

# Track if alert thread is running
alert_running = False

# 3. UTILITY FUNCTIONS
def draw_centroids(cropped, bb, max_label, max_val, fps, draw_fps):
    """
    Draws a bounding box, centroid, label, confidence score, and optionally framerate on the image.

    Args:
        cropped (ndarray): The cropped image to draw on.
        bb (dict): Bounding box information with keys 'x', 'y', 'width', 'height'.
        max_label (str): The label with the highest probability.
        max_val (float): The confidence score of the label.
        fps (float): The current framerate.
        draw_fps (bool): Whether to draw the framerate on the image.

    Returns:
        ndarray: The modified image with the bounding box, centroid, label, and other information drawn.
    """

    # Validate bounding box keys
    required_keys = {'x', 'y', 'width', 'height'}
    if not all(key in bb for key in required_keys):
        raise ValueError(f"Bounding box must contain keys {required_keys}")

    # Compute scaled dimensions and positions
    center_x = int((bb['x'] + bb['width'] / 2) * scale_factor)
    center_y = int((bb['y'] + bb['height'] / 2) * scale_factor)
    rect_width = int(bb['width'] * scale_factor)
    rect_height = int(bb['height'] * scale_factor)
    top_left = (center_x - rect_width // 2, center_y - rect_height // 2)
    bottom_right = (center_x + rect_width // 2, center_y + rect_height // 2)

    # Draw the rectangle and centroid
    cv2.circle(cropped, (center_x, center_y), 5, (0, 0, 255), -1)  # Centroid (red dot)
    cv2.rectangle(cropped, top_left, bottom_right, (0, 255, 0), 1)  # Bounding box (green)

    # Add label above the rectangle
    label_text = f"{bb.get('label', 'Unknown')}: {bb.get('value', 0):.2f}"
    cv2.putText(cropped, label_text, (top_left[0], top_left[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Add label and confidence score below the frame if label is valid
    if max_label in allowed_labels:
        cv2.putText(cropped, max_label, (0, res_height - 20), cv2.FONT_HERSHEY_PLAIN, 1, (255, 0, 0), 2)
        cv2.putText(cropped, f"{round(max_val, 2)}", (0, res_height - 2), cv2.FONT_HERSHEY_PLAIN, 1, (255, 0, 0), 2)

    # Optionally draw the framerate
    if draw_fps:
        cv2.putText(cropped, f"FPS: {round(fps, 2)}", (0, 12), cv2.FONT_HERSHEY_PLAIN, 1, (255, 0, 0), 2)

    return cropped

def save_bounding_boxes_to_file(bounding_boxes):
    """
    Save bounding boxes to a JSON file. If the file does not exist or is corrupted,
    create a new file and store the data.
    """
    try:
        # Initialize an empty list for data
        data = []

        # Check if the file exists
        if os.path.exists(bounding_boxes_file):
            with open(bounding_boxes_file, "r") as file:
                try:
                    data = json.load(file)  # Load existing data
                except json.JSONDecodeError:
                    print("WARNING: The file is corrupted or empty. Starting with a new file.")
        else:
            print("INFO: No existing bounding_boxes.json file found. Creating a new one.")

        # Add the new bounding boxes to the data
        data.extend(bounding_boxes)

        # Write the updated data back to the file
        with open(bounding_boxes_file, "w") as file:
            json.dump(data, file, indent=4)
        # print(f"Bounding boxes saved to {bounding_boxes_file}")
    except Exception as e:
        print("ERROR: Failed to save bounding boxes to file.")
        print("Exception:", e)

def save_bounding_boxes_thread():
    """Save bounding boxes in batch."""
    while True:
        bounding_boxes = bounding_box_queue.get()
        if bounding_boxes is None:
            break  # Exit the thread if a 'None' signal is received
        try:
            for batch in bounding_boxes:
                save_bounding_boxes_to_file(batch)
        except Exception as e:
            print(f"ERROR saving bounding boxes: {e}")
        finally:
            bounding_box_queue.task_done()

def save_images_thread():
    """Save cropped images in batch."""
    while True:
        items = image_queue.get()
        if items is None:
            break
        for image_counter, cropped_image in items:  # batch iteration
            image_filename = f"{cropped_images_folder}/capture_{image_counter:05d}.jpg"
            cv2.imwrite(image_filename, cv2.cvtColor(cropped_image, cv2.COLOR_RGB2BGR))
            # print(f"Cropped image saved to {image_filename}")
        image_queue.task_done()

def alert(condition):
    """Trigger an alert using GPIO (LED and Buzzer)."""
    try:
        import time  # Ensure the time module is imported
        import gpiod  # Ensure the gpiod module is imported for GPIO control
        
        # Blink duration (1 seconds) and on-off interval (0.3 seconds)
        alert_duration = 1
        blink_interval = 0.3
        start_time = time.time()
        
        # Loop to blink for a specified duration
        while time.time() - start_time < alert_duration:
            led_line.set_value(1)  # Turn on LED
            buzzer_line.set_value(1)  # Turn on buzzer
            time.sleep(blink_interval)  # Wait for the interval
            
            led_line.set_value(0)  # Turn off LED
            buzzer_line.set_value(0)  # Turn off buzzer
            time.sleep(blink_interval)  # Wait for the interval

    except Exception as e:
        print(f"ERROR: {e}")
    finally:
        # Ensure the LED and buzzer are turned off at the end
        led_line.set_value(0)
        buzzer_line.set_value(0)
        
# Utility function to write alert logs to a JSON file
def write_alert_log_to_file(condition, percentage):
    """
    Append alert logs to a JSON file.
    
    Args:
        condition (str): The condition that triggered the alert (e.g., 'drowsiness').
        percentage (float): The percentage (e.g., PERCLOS) that triggered the alert.
    """
    log_entry = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "condition": condition,
        "percentage": round(percentage, 2)
    }
    
    try:
        # Load existing logs or start a new list
        if os.path.exists(alert_log_file):
            with open(alert_log_file, "r") as file:
                try:
                    logs = json.load(file)
                except json.JSONDecodeError:
                    print("WARNING: Log file corrupted or empty, starting new log.")
                    logs = []
        else:
            logs = []
        
        # Append the new log entry
        logs.append(log_entry)
        
        # Write back to the JSON file
        with open(alert_log_file, "w") as file:
            json.dump(logs, file, indent=4)
            print(f"Alert logged: {log_entry}")
    except Exception as e:
        print(f"ERROR: Could not write alert log. Exception: {e}")

# Threaded_alert to log alerts with percentage
def threaded_alert(condition, percentage):
    """Run alert in a separate thread and log the alert."""
    global alert_running
    if not alert_running:  # Prevent multiple alerts from running simultaneously
        alert_running = True
        
        # Define a wrapper function to reset `alert_running` after execution
        def alert_wrapper():
            try:
                if percentage > perclos_threshold_alert:
                    alert(condition)
                write_alert_log_to_file(condition, percentage)  # Log the alert with percentage
            finally:
                global alert_running
                alert_running = False
        
        # Start the thread
        thread = threading.Thread(target=alert_wrapper, daemon=True)
        thread.start()

def cleanup_gpio():
    """Clean up GPIO resources on program exit."""
    try:
        if led_line:
            led_line.release()
        if buzzer_line:
            buzzer_line.release()
        if chip:
            chip.close()
        print("GPIO cleaned up successfully.")
    except Exception as e:
        print(f"ERROR during GPIO cleanup: {e}")

cleanup_called = False

def cleanup(signal=None, frame=None):
    """Clean up resources during shutdown."""
    print("Graceful shutdown initiated...")
    global running
    running = False  # termintain loop

    try:            
        if bounding_box_batch:
            bounding_box_queue.put(bounding_box_batch)
            print("Final bounding box batch added to queue.")
        if image_batch:
            image_queue.put(image_batch)
            print("Final image batch added to queue.")
            
        # Give 'None' signal into thread queue
        bounding_box_queue.put(None)
        image_queue.put(None)

        print("Waiting for threads to finish...")
        executor.shutdown(wait=True)

        if 'runner' in globals() and runner:
            runner.stop()
        if 'camera' in globals() and camera:
            camera.stop()
            camera.close()
            
        if buzzer_line:
            buzzer_line.set_value(1)
            time.sleep(0.5)
            buzzer_line.set_value(0)

        cleanup_gpio()

        print("Resources cleaned up successfully.")
    except Exception as e:
        print(f"ERROR during cleanup: {e}")
    finally:
        sys.exit(0)
        
def adjust_brightness_contrast(image, alpha=1.5, beta=50):
    """
    Adjusts brightness and contrast of an image.
    Args:
        image (ndarray): Input image.
        alpha (float): Contrast control [1.0-3.0].
        beta (int): Brightness control [0-100].
    Returns:
        ndarray: Brightness and contrast adjusted image.
    """
    return cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
    
def denoise_image(image):
    """
    Denoise the input image using Non-Local Means Denoising.
    Args:
        image (ndarray): Input image.
    Returns:
        ndarray: Denoised image.
    """
    return cv2.fastNlMeansDenoisingColored(image, None, 10, 10, 7, 21)
    
def apply_clahe(image):
    """
    Apply CLAHE to enhance the image contrast.
    Args:
        image (ndarray): Input image in BGR format.
    Returns:
        ndarray: Image with enhanced contrast.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    limg = cv2.merge((cl, a, b))
    return cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
    
def gamma_correction(image, gamma=1.5):
    """
    Apply gamma correction to adjust the image's brightness.
    Args:
        image (ndarray): Input image.
        gamma (float): Gamma value (higher values increase brightness).
    Returns:
        ndarray: Gamma-corrected image.
    """
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(256)]).astype("uint8")
    return cv2.LUT(image, table)

# 4. SETUP
def setup_gpio():
    """Set up GPIO for LED and buzzer."""
    global chip, led_line, buzzer_line
    chip = gpiod.Chip('gpiochip4')
    led_line = chip.get_line(led_pin)
    buzzer_line = chip.get_line(buzzer_pin)
    led_line.request(consumer="LED", type=gpiod.LINE_REQ_DIR_OUT)
    buzzer_line.request(consumer="Buzzer", type=gpiod.LINE_REQ_DIR_OUT)

def setup_model():
    """Initialize the Edge Impulse model."""
    global runner
    runner = ImageImpulseRunner(model_path)
    try:
        model_info = runner.init()
        print("Model name:", model_info['project']['name'])
        print("Model owner:", model_info['project']['owner'])
    except Exception as e:
        print("ERROR: Could not initialize model")
        print("Exception:", e)
        if runner:
            runner.stop()
        sys.exit(1)
        
def monitor_power_button():
    """Monitor power button and trigger cleanup on press."""
    try:
        device = InputDevice(power_button_device)
        print(f"Monitoring power button on {power_button_device}...")
        for event in device.read_loop():
            if event.type == ecodes.EV_KEY:  # Key event
                key_event = categorize(event)
                if key_event.keycode == 'KEY_POWER':  # Power button
                    if key_event.keystate == 1:  # Key press
                        print("Power button pressed. Initiating cleanup...")
                        cleanup(None, None)
    except FileNotFoundError:
        print(f"Error: Device {power_button_device} not found.")
    except Exception as e:
        print(f"Error in power button monitoring: {e}")


# 5. MAIN LOGIC
def main():
    """Main function to run live inference."""
    setup_gpio()
    setup_model()

    # Start threads for saving images and bounding boxes
    executor.submit(save_images_thread)
    executor.submit(save_bounding_boxes_thread)

    image_counter, closed_frames, frames_loop = 0, 0, 0
    fps = 0
    
    last_count_objects = 0
    last_change_time = time.time()
    with Picamera2() as camera:
        config = camera.create_video_configuration(main={"size": (res_width, res_height), "format": cam_format}, transform=libcamera.Transform(hflip=True))
        camera.configure(config)
        camera.start()
        global running

        try:
            while running:
                timestamp = cv2.getTickCount()
                img = camera.capture_array()

                if rotation:
                    img = cv2.rotate(img, {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[ROTATION])
                    
                # Brightness and contrast adjustment
                # img = adjust_brightness_contrast(img)
                
                # Denoising
                # img = denoise_image(img)
                
                # CLAHE
                # img = apply_clahe(img)
                
                # Gamma Correction
                # img = gamma_correction(img)


                features, cropped = runner.get_features_from_image_auto_studio_setings(img)
                
                if scale_factor != 1:
                    cropped = cv2.resize(cropped, (cropped.shape[1] * scale_factor, cropped.shape[0] * scale_factor))
                    
                cropped = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)

                try:
                    res = runner.classify(features)
                except Exception as e:
                    print("ERROR: Could not perform inference")
                    print("Exception:", e)
                    continue

                if res and "bounding_boxes" in res["result"]:
                    for bb in res["result"]["bounding_boxes"]:
                        if bb['label'] in allowed_labels and bb['value'] > 0:
                            closed_frames += 1
                            bounding_boxes = [{'label': bb['label'], 'x': bb['x'], 'y': bb['y'], 'width': bb['width'], 'height': bb['height'], 'confidence': bb['value'], 'fps': fps, 'inference': res['timing']['classification'], 'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")}]
                            print("bounding_boxes", bounding_boxes)
                            cropped = draw_centroids(cropped, bb, bb['label'], bb['value'], fps, True)

                            # add bounding box to batch
                            bounding_box_batch.append(bounding_boxes)
                            image_batch.append((image_counter, cropped))
                            image_counter += 1
                        
                if frames_loop > frames_interval:
                    frames_loop = 0
                    perclos = (closed_frames / frames_interval) * 100
                    closed_frames = 0
                    if perclos > perclos_threshold_log:
                        threaded_alert("drowsiness", perclos)

                frames_loop += 1
                frame_time = (cv2.getTickCount() - timestamp) / cv2.getTickFrequency()
                fps = 1 / frame_time
                
                # Delay 30ms for supporting FPS ~30
                time.sleep(0.03) 

                v2.imshow("Frame", cropped)
                if cv2.waitKey(1) == ord('q'):
                    break

        finally:
            try:
                # Clean up resources and signal threads to stop
                print("Exiting inference loop. Cleaning up resources...")
                if 'camera' in locals() and camera:
                    camera.stop()
                    camera.close()

                bounding_box_queue.put(None)
                image_queue.put(None)
                executor.shutdown(wait=True)
                
                if buzzer_line:
                    buzzer_line.set_value(1)
                    time.sleep(0.5)
                    buzzer_line.set_value(0)

                # Cleanup GPIO
                cleanup_gpio()
                print("All resources cleaned up successfully.")
            except Exception as e:
                print(f"ERROR during final cleanup: {e}")
            finally:
                cv2.destroyAllWindows()


# Signal handler
signal.signal(signal.SIGTERM, cleanup)
signal.signal(signal.SIGINT, cleanup)  # Untuk menangani Ctrl+C saat testing manual

# Power button monitoring
power_button_thread = threading.Thread(target=monitor_power_button, daemon=True)
power_button_thread.start()

if __name__ == "__main__":
    main()
