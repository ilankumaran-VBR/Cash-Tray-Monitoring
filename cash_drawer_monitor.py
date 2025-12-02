#!/usr/bin/env python3

import os
import sys
import time
import smtplib
import base64
import json
import getpass
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

try:
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
except ImportError:
    print("✗ Missing cryptography library")
    sys.exit(1)

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')


class CredentialManager:

    def __init__(self, credentials_file='secure_credentials.enc'):
        self.credentials_file = credentials_file

    def _derive_key(self, password, salt):
        kdf = PBKDF2HMAC(
            algorithm=hashes.SHA256(),
            length=32,
            salt=salt,
            iterations=100000,
        )
        return base64.urlsafe_b64encode(kdf.derive(password.encode()))

    def save_credentials(self, email, password, master_password):
        try:
            salt = os.urandom(16)
            key = self._derive_key(master_password, salt)
            fernet = Fernet(key)

            credentials_data = {
                'email': email,
                'password': password,
                'created': datetime.now().isoformat()
            }

            encrypted_data = fernet.encrypt(json.dumps(credentials_data).encode())

            with open(self.credentials_file, 'wb') as f:
                f.write(salt + encrypted_data)

            print(f"✓ Credentials saved securely to {self.credentials_file}")
            return True

        except Exception as e:
            print(f"✗ Error saving credentials: {e}")
            return False

    def load_credentials(self, master_password):
        try:
            if not os.path.exists(self.credentials_file):
                print(f"✗ Credentials file {self.credentials_file} not found")
                return None

            with open(self.credentials_file, 'rb') as f:
                data = f.read()

            salt = data[:16]
            encrypted_data = data[16:]

            key = self._derive_key(master_password, salt)
            fernet = Fernet(key)

            decrypted_data = fernet.decrypt(encrypted_data)
            credentials = json.loads(decrypted_data.decode())

            print("✓ Credentials loaded successfully")
            return credentials

        except Exception as e:
            print(f"✗ Error loading credentials: {e}")
            print("This could be due to:")
            print("  - Wrong master password")
            print("  - Corrupted credentials file")
            return None

    def _safe_password_input(self, prompt):
        try:
            return getpass.getpass(prompt).strip()
        except Exception as e:
            print(f"getpass failed ({e}), falling back to visible input")
            print("WARNING: Password will be visible on screen!")
            return input(prompt).strip()

    def setup_credentials(self):
        print("=" * 50)
        print("SECURE CREDENTIAL SETUP")
        print("=" * 50)

        email = input("Enter your Outlook email: ").strip()
        if not email or '@' not in email:
            print("✗ Invalid email address")
            return False

        print(f"Email entered: {email}")

        email_password = self._safe_password_input("Enter your Outlook password: ")
        if not email_password:
            print("✗ Password cannot be empty")
            return False

        print("✓ Outlook password entered")

        master_password = self._safe_password_input("Master password (min 6 chars): ")
        if len(master_password) < 6:
            print("✗ Master password must be at least 6 characters")
            return False

        confirm_password = self._safe_password_input("Confirm master password: ")
        if master_password != confirm_password:
            print("✗ Passwords don't match")
            return False

        print("✓ Passwords match")
        print("\nSaving encrypted credentials...")

        result = self.save_credentials(email, email_password, master_password)
        if result:
            print("✓ Setup completed successfully!")

        return result


class VideoEmailHandler(FileSystemEventHandler):
    
    def __init__(self, email_config):
        self.email_config = email_config
        self.processed_files = set()

    def on_created(self, event):
        if event.is_directory:
            return

        file_path = event.src_path
        file_name = os.path.basename(file_path)

        if self.is_video_file(file_name):
            print(f"\n[NEW VIDEO] Detected: {file_name}")
            # Wait for file to be fully written
            time.sleep(70)
            
            if file_path not in self.processed_files:
                self.send_video_alert(file_path)
                self.processed_files.add(file_path)

    def is_video_file(self, filename):
        """Check if file is a video based on extension"""
        video_extensions = ['.mp4', '.avi', '.mov', '.mkv']
        return any(filename.lower().endswith(ext) for ext in video_extensions)

    def send_video_alert(self, video_path):
        try:
            file_name = os.path.basename(video_path)
            file_size = os.path.getsize(video_path)
            file_size_mb = round(file_size / (1024 * 1024), 2)

            print(f"[EMAIL] Preparing to send {file_name} ({file_size_mb} MB)")

            msg = MIMEMultipart()
            msg['From'] = self.email_config['sender_email']
            msg['To'] = ', '.join(self.email_config['recipients'])

            recording_time = "Unknown"
            try:
                parts = file_name.replace('.mp4', '').split('_')
                if len(parts) >= 4:
                    date_str = parts[-2]  # 20241125
                    time_str = parts[-1]  # 143022
                    recording_time = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]} {time_str[:2]}:{time_str[2:4]}:{time_str[4:6]}"
            except:
                pass

            if file_size_mb > 25:
                # File too large for email attachment
                print(f"[WARNING] File too large ({file_size_mb} MB > 25 MB limit)")
                msg['Subject'] = "ALERT: Cash Drawer Left Open - Large Video File"

                body = f"""
CASH DRAWER SECURITY ALERT - Extended Opening Detected

Video Details:
Recording Time: {recording_time}
File Size: {file_size_mb} MB
Duration: 15+ seconds (drawer left open)
Location: {video_path}

WARNING: A cash drawer was detected open for an extended period (15+ seconds).

The recorded video file is too large to attach to this email ({file_size_mb} MB exceeds 25 MB limit).

IMMEDIATE ACTION REQUIRED:
Please access the system directly to review the video file at:
{video_path}

---
This is an automated alert from your Cash Drawer Monitoring System.
Review the footage as soon as possible.
                """
            else:
                # Normal email with attachment
                msg['Subject'] = "ALERT: Cash Drawer Left Open - Extended Period"

                body = f"""
CASH DRAWER SECURITY ALERT - Extended Opening Detected

Video Details:
Recording Time: {recording_time}
Duration: 15+ seconds (drawer left open)

WARNING: A cash drawer was detected open for an extended period (15+ seconds).
The video recording is attached to this email for your immediate review.

IMMEDIATE ACTION REQUIRED:
Please review the attached video footage to verify:
- No unauthorized access
- Proper handling procedures followed
- No security concerns present

---
This is an automated alert from your Cash Drawer Monitoring System.
Videos are only generated when drawers remain open for 15+ seconds.
                """

                self.attach_video(msg, video_path)

            msg.attach(MIMEText(body, 'plain'))

            self.send_email(msg)
            print(f"[SUCCESS] Email sent for {file_name}")

        except Exception as e:
            print(f"[FAILED] Could not send email for {video_path}: {str(e)}")

    def attach_video(self, msg, video_path):
        try:
            with open(video_path, "rb") as attachment:
                part = MIMEBase('application', 'octet-stream')
                part.set_payload(attachment.read())

            encoders.encode_base64(part)
            filename = os.path.basename(video_path)
            part.add_header('Content-Disposition', f'attachment; filename= {filename}')
            msg.attach(part)

        except Exception as e:
            print(f"[ERROR] Failed to attach video {video_path}: {str(e)}")
            raise

    def send_email(self, msg):
        server = None
        try:
            server = smtplib.SMTP(self.email_config['smtp_server'], self.email_config['smtp_port'])
            server.starttls()
            server.login(self.email_config['sender_email'], self.email_config['sender_password'])

            server.sendmail(
                self.email_config['sender_email'],
                self.email_config['recipients'],
                msg.as_string()
            )

        except smtplib.SMTPAuthenticationError as e:
            print(f"[ERROR] SMTP Authentication Error: {str(e)}")
            raise
        except Exception as e:
            print(f"[ERROR] Email sending error: {str(e)}")
            raise
        finally:
            if server:
                try:
                    server.quit()
                except:
                    pass


class VideoMonitor:
    
    def __init__(self, watch_folder, email_config):
        self.watch_folder = watch_folder
        self.email_config = email_config
        self.observer = None

        if not os.path.exists(watch_folder):
            os.makedirs(watch_folder)
            print(f"[INFO] Created watch folder: {watch_folder}")

    def test_email_config(self):
        try:
            print("[TEST] Testing email configuration...")
            server = smtplib.SMTP(self.email_config['smtp_server'], self.email_config['smtp_port'])
            server.starttls()
            server.login(self.email_config['sender_email'], self.email_config['sender_password'])
            server.quit()
            print("[SUCCESS] Email configuration test passed")
            return True
        except Exception as e:
            print(f"[FAILED] Email configuration test failed: {str(e)}")
            return False

    def start_monitoring(self):
        try:
            if not self.test_email_config():
                print("[ERROR] Email configuration test failed")
                return False

            print(f"[START] Starting video monitoring on: {self.watch_folder}")

            event_handler = VideoEmailHandler(self.email_config)
            self.observer = Observer()
            self.observer.schedule(event_handler, self.watch_folder, recursive=False)
            self.observer.start()

            print("[SUCCESS] Video monitoring started")
            self.send_startup_notification()
            return True

        except Exception as e:
            print(f"[FAILED] Could not start monitoring: {str(e)}")
            return False

    def stop_monitoring(self):
        """Stop monitoring"""
        if self.observer:
            self.observer.stop()
            self.observer.join()
            print("[STOP] Video monitoring stopped")

    def run_continuous(self):
        """Run monitoring continuously until interrupted"""
        if self.start_monitoring():
            try:
                print("\n[MONITORING] Press Ctrl+C to stop...\n")
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                print("\n[INTERRUPT] Stopping monitoring...")
                self.stop_monitoring()

    def send_startup_notification(self):
        """Send notification that monitoring has started"""
        try:
            msg = MIMEMultipart()
            msg['From'] = self.email_config['sender_email']
            msg['To'] = ', '.join(self.email_config['recipients'])
            msg['Subject'] = "Cash Drawer Monitor Started Successfully"

            body = f"""
CASH DRAWER MONITORING SYSTEM: ONLINE

Your cash drawer monitoring system has started successfully.

Monitoring Details:

Started At: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Email Alerts: Enabled
Recipients: {len(self.email_config['recipients'])} recipient(s)

The system will automatically send email alerts with video attachments whenever:
- A cash drawer is detected open
- The drawer remains open for 15+ seconds


Alert Configuration:
- Monitoring: Real-time
- Video Format: MP4
- Email: Immediate delivery

---
Cash Drawer Monitoring System - Automated Alerts
            """

            msg.attach(MIMEText(body, 'plain'))

            server = smtplib.SMTP(self.email_config['smtp_server'], self.email_config['smtp_port'])
            server.starttls()
            server.login(self.email_config['sender_email'], self.email_config['sender_password'])
            server.sendmail(
                self.email_config['sender_email'],
                self.email_config['recipients'],
                msg.as_string()
            )
            server.quit()

            print("[SUCCESS] Startup notification sent")

        except Exception as e:
            print(f"[WARNING] Failed to send startup notification: {str(e)}")


def load_recipients_from_file(filename='email_names.txt'):
    recipients = []
    try:
        if os.path.exists(filename):
            with open(filename, 'r', encoding='utf-8') as f:
                for line in f:
                    email = line.strip()
                    if email and '@' in email and not email.startswith('#'):
                        recipients.append(email)
            print(f"[INFO] Loaded {len(recipients)} recipient(s) from {filename}")
        else:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("# Add recipient email addresses (one per line)\n")
                f.write("# Lines starting with # are comments\n")
                f.write("manager@company.com\n")
                f.write("security@company.com\n")
            print(f"[INFO] Created sample {filename}. Please update with actual email addresses.")

    except Exception as e:
        print(f"[ERROR] Error loading recipients from {filename}: {str(e)}")

    return recipients


def get_email_config(master_password=None, recipients_file='email_names.txt', 
                     credentials_file='secure_credentials.enc'):
    try:
        cred_manager = CredentialManager(credentials_file)

        if not os.path.exists(cred_manager.credentials_file):
            print("[SETUP] No encrypted credentials found. Setting up new credentials...")
            if not cred_manager.setup_credentials():
                return None

        if master_password is None:
            try:
                master_password = getpass.getpass("Enter master password: ")
            except Exception as e:
                print(f"[ERROR] Cannot get password input: {e}")
                return None

        credentials = cred_manager.load_credentials(master_password)
        if not credentials:
            return None

        recipients = load_recipients_from_file(recipients_file)
        if not recipients:
            print(f"[ERROR] No valid recipients found in {recipients_file}")
            return None

        config = {
            'sender_email': credentials['email'],
            'sender_password': credentials['password'],
            'smtp_server': 'smtp-mail.outlook.com',
            'smtp_port': 587,
            'recipients': recipients
        }

        return config

    except Exception as e:
        print(f"[ERROR] Email configuration error: {str(e)}")
        return None


def start_monitoring(watch_folder='Recordings', master_password=None):
    try:
        print("=" * 60)
        print("CASH DRAWER VIDEO MONITORING SYSTEM")
        print("=" * 60)
        
        email_config = get_email_config(master_password)
        if not email_config:
            return None

        print(f"\n[CONFIG] Monitoring folder: {watch_folder}")
        print(f"[CONFIG] Email alerts to: {len(email_config['recipients'])} recipients")
        print(f"[CONFIG] Sender: {email_config['sender_email']}\n")

        monitor = VideoMonitor(watch_folder, email_config)
        monitor.run_continuous()

        return monitor

    except Exception as e:
        print(f"[ERROR] Application failed: {str(e)}")
        return None


def main():
    print("=" * 60)
    print("CASH DRAWER VIDEO MONITORING SYSTEM")
    print("=" * 60)

    try:
        from cryptography.fernet import Fernet
        print("✓ Cryptography library found")
    except ImportError:
        print("✗ Missing cryptography library")
        print("Install with: pip install cryptography")
        return

    start_monitoring()


if __name__ == "__main__":
    main()