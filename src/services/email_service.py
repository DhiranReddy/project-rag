import logging
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from src.config import Settings

logger = logging.getLogger(__name__)

class EmailService:
    """Helper service to format and send emails (e.g. OTP verification codes)."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self.enabled = False

        if settings.smtp_username and settings.smtp_password:
            self.enabled = True
            logger.info("SMTP service initialized successfully (host=%s, port=%d).", settings.smtp_host, settings.smtp_port)
        else:
            logger.warning("SMTP configuration missing. EmailService will run in log-only fallback mode (codes printed to server console).")

    def send_otp_email(self, recipient_email: str, otp_code: str, action: str = "verification") -> bool:
        """Send a 6-digit OTP code to the recipient email."""
        subject = f"Atlas Account {action.capitalize()} Code: {otp_code}"
        
        # HTML formatting for the email body
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="utf-8">
            <style>
                body {{
                    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
                    background-color: #ECEAE4;
                    color: #1C1E2E;
                    padding: 2rem;
                    margin: 0;
                }}
                .card {{
                    background-color: #FFFFFF;
                    border: 1px solid #D4D2CC;
                    border-radius: 12px;
                    padding: 2.5rem;
                    max-width: 480px;
                    margin: 0 auto;
                    box-shadow: 0 4px 12px rgba(0,0,0,0.03);
                }}
                h1 {{
                    font-family: Georgia, serif;
                    font-weight: normal;
                    font-size: 1.75rem;
                    margin-top: 0;
                    margin-bottom: 1.5rem;
                    color: #1C1E2E;
                }}
                .code-box {{
                    background-color: #F7F6F3;
                    border: 1px solid #ECEAE4;
                    border-radius: 8px;
                    font-size: 2.25rem;
                    font-weight: bold;
                    letter-spacing: 0.15em;
                    text-align: center;
                    padding: 1.25rem;
                    margin: 2rem 0;
                    color: #1C1E2E;
                    font-family: monospace;
                }}
                .footer {{
                    font-size: 0.8rem;
                    color: #555568;
                    margin-top: 2rem;
                    border-top: 1px solid #ECEAE4;
                    padding-top: 1rem;
                    text-align: center;
                }}
            </style>
        </head>
        <body>
            <div class="card">
                <h1>Verify your Atlas account</h1>
                <p>Hello,</p>
                <p>You requested a code to complete your <strong>{action}</strong> on Atlas. Use the 6-digit code below to proceed. This code is valid for <strong>{self.settings.otp_expiry_minutes} minutes</strong>.</p>
                
                <div class="code-box">{otp_code}</div>
                
                <p>If you did not request this code, please ignore this email.</p>
                
                <div class="footer">
                    © 2026 Atlas Knowledge Systems. Made with quiet conviction.
                </div>
            </div>
        </body>
        </html>
        """

        if not self.enabled:
            # Local/Console fallback logging
            logger.info("=========================================")
            logger.info("OTP EMAIL LOG FALLBACK:")
            logger.info("Recipient: %s", recipient_email)
            logger.info("Subject: %s", subject)
            logger.info("OTP Code: %s", otp_code)
            logger.info("=========================================")
            return True

        # Send via SMTP
        try:
            msg = MIMEMultipart("alternative")
            msg["Subject"] = subject
            msg["From"] = self.settings.smtp_sender or self.settings.smtp_username
            msg["To"] = recipient_email

            msg.attach(MIMEText(html_content, "html"))

            # Determine port connection types
            if self.settings.smtp_port == 465:
                # SSL connection
                with smtplib.SMTP_SSL(self.settings.smtp_host, self.settings.smtp_port, timeout=10) as server:
                    server.login(self.settings.smtp_username, self.settings.smtp_password)
                    server.sendmail(msg["From"], recipient_email, msg.as_string())
            else:
                # STARTTLS connection
                with smtplib.SMTP(self.settings.smtp_host, self.settings.smtp_port, timeout=10) as server:
                    server.starttls()
                    server.login(self.settings.smtp_username, self.settings.smtp_password)
                    server.sendmail(msg["From"], recipient_email, msg.as_string())

            logger.info("OTP email successfully sent to %s via SMTP.", recipient_email)
            return True
        except Exception as e:
            logger.error("Failed to send OTP email to %s: %s", recipient_email, e)
            return False
