import logging
from typing import Optional
from appwrite.client import Client
from appwrite.services.storage import Storage
from appwrite.input_file import InputFile
from src.config import Settings

logger = logging.getLogger(__name__)

class AppwriteStorage:
    """Helper service to upload, download, and delete files on Appwrite Cloud Storage."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.enabled = False
        self.storage = None
        
        if settings.appwrite_project_id and settings.appwrite_api_key and settings.appwrite_bucket_id:
            try:
                self.client = Client()
                self.client.set_endpoint(settings.appwrite_endpoint)
                self.client.set_project(settings.appwrite_project_id)
                self.client.set_key(settings.appwrite_api_key)
                self.storage = Storage(self.client)
                self.enabled = True
                logger.info("Appwrite Storage service initialized successfully.")
            except Exception as e:
                logger.error("Failed to initialize Appwrite client: %s", e)
        else:
            logger.warning("Appwrite configuration variables missing. Falling back to local disk storage.")

    def upload_file(self, local_path: str, file_id: str) -> Optional[dict]:
        """Upload a file to Appwrite bucket."""
        if not self.enabled or not self.storage:
            return None
        try:
            return self.storage.create_file(
                bucket_id=self.settings.appwrite_bucket_id,
                file_id=file_id,
                file=InputFile.from_path(local_path)
            )
        except Exception as e:
            logger.error("Appwrite upload failed for %s: %s", local_path, e)
            raise e

    def download_file(self, file_id: str) -> Optional[bytes]:
        """Download file content from Appwrite bucket."""
        if not self.enabled or not self.storage:
            return None
        try:
            return self.storage.get_file_download(
                bucket_id=self.settings.appwrite_bucket_id,
                file_id=file_id
            )
        except Exception as e:
            logger.error("Appwrite download failed for file %s: %s", file_id, e)
            raise e

    def delete_file(self, file_id: str) -> bool:
        """Delete a file from Appwrite bucket."""
        if not self.enabled or not self.storage:
            return False
        try:
            self.storage.delete_file(
                bucket_id=self.settings.appwrite_bucket_id,
                file_id=file_id
            )
            return True
        except Exception as e:
            logger.error("Appwrite delete failed for file %s: %s", file_id, e)
            return False
