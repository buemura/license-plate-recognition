import os
from abc import ABC, abstractmethod
from pathlib import Path

import aiofiles

from app.core.config import get_settings


class StorageService(ABC):
    @abstractmethod
    async def save(self, filename: str, content: bytes) -> str:
        """Save file and return the URL/path to access it."""
        pass

    @abstractmethod
    async def delete(self, filename: str) -> bool:
        """Delete file and return success status."""
        pass

    @abstractmethod
    async def get_url(self, filename: str) -> str:
        """Get the URL to access the file."""
        pass


class LocalStorageService(StorageService):
    def __init__(self, upload_dir: str):
        self.upload_dir = Path(upload_dir)
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    async def save(self, filename: str, content: bytes) -> str:
        file_path = self.upload_dir / filename
        async with aiofiles.open(file_path, "wb") as f:
            await f.write(content)
        return f"/uploads/{filename}"

    async def delete(self, filename: str) -> bool:
        file_path = self.upload_dir / filename
        if file_path.exists():
            os.remove(file_path)
            return True
        return False

    async def get_url(self, filename: str) -> str:
        return f"/uploads/{filename}"

    def get_absolute_path(self, filename: str) -> Path:
        return self.upload_dir / filename


def get_storage_service() -> StorageService:
    return LocalStorageService(upload_dir=get_settings().upload_dir)
