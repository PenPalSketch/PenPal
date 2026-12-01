import smtplib
import ssl
from email.message import EmailMessage

GMAIL_USER = "penpalbooth@gmail.com"
GMAIL_APP_PASSWORD = "placeholder"  # 16-letter Google app password, no spaces


def send_image(to_addr, image_bytes, filename="my-drawing.jpg"):
    """Email the image as an attachment through Gmail SMTP."""
    msg = EmailMessage()
    msg["From"] = GMAIL_USER
    msg["To"] = to_addr
    msg["Subject"] = "Your drawing from Pen Pal Canvas"
    msg.set_content("Thanks for stopping by! Your drawing is attached.")
    msg.add_attachment(image_bytes, maintype="image", subtype="jpeg", filename=filename)

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context(), timeout=15) as server:
        server.login(GMAIL_USER, GMAIL_APP_PASSWORD)
        server.send_message(msg)