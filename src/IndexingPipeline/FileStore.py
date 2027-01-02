from pathlib import Path
import shutil
from datetime import datetime, timezone
from dataclasses import dataclass

@dataclass(frozen=True)
class FileInfo:
    name: str
    size: int
    modified: datetime
    extension: str

class FileStore:
    def __init__(self, folder_path: str) -> None:
        self.folder = Path(folder_path)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _resolve(self, file_name: str) -> Path:
        if Path(file_name).name != file_name:
            raise ValueError(f"Expected a file name, not a path: {file_name}")

        path = self.folder / file_name
        if not path.is_file():
            raise FileNotFoundError(f"No such file in store: {file_name}")
        return path

    def __len__(self) -> int:
        return sum(1 for file in self.folder.iterdir() if file.is_file())

    def list_files(self) -> list[str]:
        return [file.name for file in self.folder.iterdir() if file.is_file()]

    def upload(self, file_path: str) -> None:
        source = Path(file_path)
        # Check if file exists
        if not source.is_file():
            raise FileNotFoundError(f"No such file: {source}")

        shutil.copy2(source, self.folder / source.name)

    def download(self, file_name: str) -> bytes:
        return self._resolve(file_name).read_bytes()

    def delete(self, file_name: str) -> None:
        self._resolve(file_name).unlink()

    def upload_folder(self, folder_path: str) -> None:
        source = Path(folder_path)
        if not source.is_dir():
            raise NotADirectoryError(f"Not a directory: {source}")

        files = [file for file in source.iterdir() if file.is_file()]
        for i, file in enumerate(files, start=1):
            try:
                self.upload(str(file))
                print(f"[{i}/{len(files)}] Uploaded {file.name}")
            except Exception as e:
                print(f"[{i}/{len(files)}] Error uploading {file.name}: {e}")

    def get_info(self, file_name: str) -> FileInfo:
        file = self._resolve(file_name)
        info = file.stat()

        return FileInfo(
            name=file_name,
            size=info.st_size,
            modified=datetime.fromtimestamp(info.st_mtime, tz=timezone.utc),
            extension=file.suffix.lower()
        )

    def empty(self) -> None:
        for file_name in self.list_files():
            self.delete(file_name)