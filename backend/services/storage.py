"""Object storage for images and artifacts: local folder or MinIO."""
import io
import shutil
from functools import lru_cache

from .. import config


class LocalStorage:
    def __init__(self, root):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key):
        p = (self.root / key).resolve()
        if self.root not in p.parents:
            raise ValueError("invalid object key")
        return p

    def put(self, key, data: bytes):
        p = self._path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)

    def get(self, key) -> bytes:
        return self._path(key).read_bytes()

    def delete_prefix(self, prefix):
        shutil.rmtree(self._path(prefix), ignore_errors=True)


class MinioStorage:
    def __init__(self):
        from minio import Minio
        self.client = Minio(config.MINIO_ENDPOINT, access_key=config.MINIO_ACCESS_KEY,
                            secret_key=config.MINIO_SECRET_KEY, secure=config.MINIO_SECURE)
        self.bucket = config.MINIO_BUCKET
        if not self.client.bucket_exists(self.bucket):
            self.client.make_bucket(self.bucket)

    def put(self, key, data: bytes):
        self.client.put_object(self.bucket, key, io.BytesIO(data), len(data))

    def get(self, key) -> bytes:
        r = self.client.get_object(self.bucket, key)
        try:
            return r.read()
        finally:
            r.close()
            r.release_conn()

    def delete_prefix(self, prefix):
        for obj in self.client.list_objects(self.bucket, prefix=prefix + "/", recursive=True):
            self.client.remove_object(self.bucket, obj.object_name)


@lru_cache
def storage():
    return MinioStorage() if config.STORAGE == "minio" else LocalStorage(config.VAR / "objects")
