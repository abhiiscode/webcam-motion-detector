# main.py
# Webcam Motion Detector - Main Application
# Detects motion via live webcam using OpenCV + streamlit-webrtc
# When motion stops - middle frame is picked and emailed as alert
# Author: Abhishek (abhiiscode)

import streamlit as st
import cv2
import glob
import os
import time
import numpy as np
from emailing import send_email
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase
import av
from PIL import Image
import threading

st.set_page_config(
    page_title="Webcam Motion Detector",
    page_icon="📷",
    layout="wide"
)

st.title("Webcam Motion Detector")
st.caption("Detects motion via webcam, captures the middle frame and sends email alert.")
st.divider()

# Create images folder to temporarily store captured motion frames
os.makedirs("images", exist_ok=True)

# Session state persists values across Streamlit reruns
# Without session_state these would reset on every frame
if "status_list" not in st.session_state:
    st.session_state.status_list = [0, 0]
if "count" not in st.session_state:
    st.session_state.count = 1
if "first_frame" not in st.session_state:
    st.session_state.first_frame = None
if "email_sent" not in st.session_state:
    st.session_state.email_sent = 0

# Live stats shown at top of page
col1, col2, col3 = st.columns(3)
col1.metric("Email Alerts Sent", st.session_state.email_sent)
col2.metric("Frames Captured", st.session_state.count - 1)
status_text = "Motion Detected" if st.session_state.status_list[-1] == 1 else "No Motion"
col3.metric("Current Status", status_text)

st.divider()


class MotionDetector(VideoProcessorBase):
    """
    VideoProcessorBase is provided by streamlit-webrtc
    recv() is called automatically for every frame captured by webcam
    All motion detection logic runs inside recv()
    """

    def __init__(self):
        # first_frame = reference background frame
        # every new frame is compared against this
        self.first_frame = None

        # status_list tracks last 2 frame statuses
        # [1, 0] = motion just stopped = trigger email
        self.status_list = [0, 0]

        # count tracks number of frames saved to images/
        self.count = 1

        # lock prevents thread conflicts during frame processing
        self.lock = threading.Lock()

    def recv(self, frame):
        # Step 1 - Convert webrtc frame to numpy array (OpenCV format)
        img = frame.to_ndarray(format="bgr24")

        # Step 2 - Convert to grayscale
        # Color info not needed for motion detection
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Step 3 - Apply Gaussian Blur to reduce noise
        # Without blur tiny pixel changes cause false motion alerts
        gray_blur = cv2.GaussianBlur(gray, (21, 21), 0)

        # Step 4 - First frame becomes the background reference
        # All future frames compared against this
        if self.first_frame is None:
            self.first_frame = gray_blur
            return av.VideoFrame.from_ndarray(img, format="bgr24")

        # Step 5 - Calculate pixel difference between reference and current frame
        # absdiff highlights pixels that have changed
        delta = cv2.absdiff(self.first_frame, gray_blur)

        # Step 6 - Threshold converts delta to pure black and white
        # Pixels with difference above 30 = white = motion area
        thresh = cv2.threshold(delta, 30, 255, cv2.THRESH_BINARY)[1]

        # Step 7 - Dilate to fill small gaps in motion regions
        dilated = cv2.dilate(thresh, None, iterations=2)

        # Step 8 - Find contours = outlines of motion regions
        contours, _ = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        status = 0  # assume no motion this frame

        for contour in contours:
            # Step 9 - Ignore tiny contours caused by noise or dust
            # Only detect motion if area is larger than 3000 pixels
            if cv2.contourArea(contour) < 3000:
                continue

            # Step 10 - Get bounding box coordinates of detected entity
            x, y, w, h = cv2.boundingRect(contour)

            # Step 11 - Draw green rectangle around detected entity
            cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 3)
            status = 1  # motion confirmed

            # Step 12 - Save current frame to images/ folder
            cv2.imwrite(f"images/{self.count}.png", img)
            self.count += 1

        # Step 13 - Keep only last 2 statuses in list
        self.status_list.append(status)
        self.status_list = self.status_list[-2:]

        # Step 14 - When motion STOPS (status was 1, now 0)
        # Pick middle frame = clearest image of detected entity
        # Send as email attachment then clean up images folder
        if self.status_list[0] == 1 and self.status_list[1] == 0:
            all_images = glob.glob("images/*.png")
            if all_images:
                # Middle frame gives clearest shot of the entity
                # First frames = entity entering (blurry)
                # Last frames = entity leaving (blurry)
                # Middle frame = entity fully in frame (clearest)
                index = int(len(all_images) / 2)
                image_with_object = all_images[index]
                try:
                    # Send middle frame as email attachment
                    send_email(image_with_object)
                    st.session_state.email_sent += 1
                except Exception as e:
                    pass

                # Delete all temporary saved frames after email sent
                for image in all_images:
                    os.remove(image)
                self.count = 1  # reset frame counter

        # Step 15 - Show motion status text on live video feed
        cv2.putText(
            img,
            "Motion: YES" if status == 1 else "Motion: NO",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0) if status == 1 else (0, 0, 255),
            2
        )

        # Step 16 - Return processed frame back to browser display
        return av.VideoFrame.from_ndarray(img, format="bgr24")


st.subheader("Live Webcam Feed")
st.write("Allow camera access when browser asks. Green box appears when motion is detected.")

# Start webcam stream in browser via WebRTC protocol
# STUN server helps establish peer to peer connection
# video=True audio=False - we only need video stream
webrtc_streamer(
    key="motion-detector",
    video_processor_factory=MotionDetector,
    rtc_configuration={"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]},
    media_stream_constraints={"video": True, "audio": False}
)

st.divider()
st.subheader("How It Works")
st.write("1. Camera captures live frames continuously")
st.write("2. Each frame is compared to the first frame using Gaussian Blur")
st.write("3. When motion is detected, frames are saved and a green box drawn")
st.write("4. When motion stops, the middle frame is picked and emailed as alert")