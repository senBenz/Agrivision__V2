from loguru import logger
import boto3
from backend.Settings import Settings
from fastapi import UploadFile
class S3_objectStorage:
    _s3_object = None
    # load the env
    def __init__(self):
        try:
            settings = Settings.load_env()
            #Cela signifie que _s3_object est partagé entre les instances.
            self.__class__._s3_object = boto3.resource(
                "s3",
                endpoint_url=settings.S3_ENDPOINT_URL,
                aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
                aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
                region_name=settings.AWS_DEFAULT_REGION,
            )
            self.check_bucket_exist(
                settings.S3_BUCKET_NAME
            )
        except Exception as expection:
            logger.error(f"error when try ot make the connection to the object storage {expection}")
            #raise Exception(f"error expection to the object s3 storage")
    # check the bucket if exist in the s3 obejct storage
    @classmethod
    def check_bucket_exist(cls,bucket_name: str)->bool:
        try:
            return any(
                bucket_name == bucetks.name
                for bucetks in cls._s3_object.buckets.all()
            )
        except Exception as exception:
            logger.error(f"error when load the bucket")
    # upload the files into object storage
    @staticmethod
    def check_create_object_storage(object_name: str,bucket_name:str)->bool:
        try:
            response = S3_objectStorage._s3_object.meta.client.list_objects_v2(
                Bucket=bucket_name,
                Prefix=object_name,
                MaxKeys = 1
            )
            return "Contents" in response
        except Exception as exception:
            logger.error(f"erro when check the object")
            raise
    @classmethod 
    def upload_content(cls,user_name:str,bucket_name:str = "bucket-agrivision"):
         try:
             bucket = cls._s3_object.Bucket(bucket_name)
             
             folder_name = f"images/user_images/oussama/"
             logger.info(f"the folder name ois {folder_name}")
             if not S3_objectStorage.check_create_object_storage(object_name=folder_name,bucket_name="bucket-agrivision"):
                 bucket.put_object(Key=folder_name)
                 logger.success(f"folder created")
             else:
                 logger.success(f"Folder already exists")
             bucket.upload_file(
    "/Users/mac/Documents/Project/ai_project/AgriVision_AI/backend/.python-version",
    f"{folder_name}.python-version"
)
         except Exception as exception:
             logger.error(f"error when try to upload the files {exception} ")            