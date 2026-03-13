# emailing.py
# This file handles sending email alerts when motion is detected
# It uses Gmail SMTP server to send the captured image as attachment
# Credentials are loaded from .streamlit/secrets.toml - never hardcoded

import smtplib
from email.message import EmailMessage
from PIL import Image
import io
import streamlit as st

# Load credentials safely from Streamlit secrets
# Never hardcode passwords in code - always use secrets
SENDER = st.secrets["SENDER"]
RECEIVER = st.secrets["RECEIVER"]
PASSWORD = st.secrets["PASSWORD"]  # Gmail App Password (16 digits)


def send_email(image_path):
    # Step 1 - Create email message object
    email_message = EmailMessage()
    email_message["Subject"] = "Motion Detected - New Entity Spotted!"
    email_message["From"] = SENDER
    email_message["To"] = RECEIVER

    # Step 2 - Set the body text of the email
    email_message.set_content("Hey! Motion was detected by your webcam. "
                               "The middle frame is attached below.")

    # Step 3 - Read the captured image from disk
    # This is the MIDDLE frame picked from all saved motion frames
    # Middle frame gives clearest image of the detected entity
    with open(image_path, "rb") as file:
        content = file.read()

    # Step 4 - Detect image format using Pillow (PNG, JPEG etc)
    # imghdr was removed in Python 3.13 so we use Pillow instead
    img = Image.open(io.BytesIO(content))
    subtype = img.format.lower()  # gives "png" or "jpeg"

    # Step 5 - Attach the image to the email
    email_message.add_attachment(
        content,
        maintype="image",
        subtype=subtype
    )

    # Step 6 - Connect to Gmail SMTP server and send
    # Port 587 is used for TLS encryption
    # starttls() upgrades connection to secure encrypted channel
    gmail = smtplib.SMTP("smtp.gmail.com", 587)
    gmail.ehlo()           # introduce ourselves to the server
    gmail.starttls()       # encrypt the connection
    gmail.login(SENDER, PASSWORD)   # login with app password
    gmail.sendmail(SENDER, RECEIVER, email_message.as_string())
    gmail.quit()           # close connection cleanly