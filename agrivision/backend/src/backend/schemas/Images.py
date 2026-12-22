from pydantic import BaseModel
from uuid import uuid4
from fastapi import UploadFile
# schema to present the images
class Upload(BaseModel):
    id: uuid4
    first_last_name: str
    email: str
    phone: str
    images: list[UploadFile]
