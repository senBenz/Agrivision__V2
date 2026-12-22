from backend.Settings import Settings
from backend.factory.app_factory import ApiGateway
from backend.repository.s3_bucket import S3_objectStorage
from loguru import logger as log
settings = Settings.load_env()

app = ApiGateway.create_app(settings=settings)
object = S3_objectStorage()
object.upload_content(user_name="hamdane")
log.info(f"{object.check_bucket_exist(settings.S3_BUCKET_NAME)}")
@app.get("/")
def hello():
      return {"message": "Hello AgriVision AI!"}
