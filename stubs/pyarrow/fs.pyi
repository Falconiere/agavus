"""Arrow filesystem operations used to publish and verify the RustFS store catalog."""

from typing import BinaryIO, overload

class FileSelector:
  def __init__(self, path: str, *, allow_not_found: bool, recursive: bool = ...) -> None: ...

class FileInfo:
  path: str
  size: int | None

class FileSystem:
  @overload
  def get_file_info(self, path: str) -> FileInfo: ...
  @overload
  def get_file_info(self, path: FileSelector) -> list[FileInfo]: ...
  def open_input_stream(self, path: str) -> BinaryIO: ...
  def open_output_stream(self, path: str) -> BinaryIO: ...

class S3FileSystem(FileSystem):
  def __init__(
    self,
    *,
    region: str,
    endpoint_override: str,
    background_writes: bool = ...,
    request_timeout: float = ...,
  ) -> None: ...

class LocalFileSystem(FileSystem):
  def create_dir(self, path: str) -> None: ...

def copy_files(
  source: str, destination: str, *, destination_filesystem: FileSystem, use_threads: bool
) -> None: ...
