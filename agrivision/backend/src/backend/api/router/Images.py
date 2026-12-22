from fastapi import APIRouter
from loguru import logger
from fastapi.exceptions import HTTPException
from backend.schemas.Images import Upload
from backend.services.validation.image_validator import Image_Validator
router = APIRouter(
    prefix="/document",
    tags=["images"]
)
@router.post("/upload")
async def UploadImages(upload_images: Upload):
    try:
        # process_images 
        images_filter = Image_Validator.validation_extension(upload_images.images)
        images_filter = Image_Validator.mme_validation(images_filter)
        images_filter = Image_Validator.size_validation(images_filter)
        images_filter = Image_Validator.integrity_validation(images_filter)
        images_filter = Image_Validator.image_dimensions_validation(images_filter)
        # know after process the image we need to save the images into minio and postgres
        
        
        return {
        "plant":"hello oussama"
        }
        # save the user into postgres and declencche the pipeline or traitement of data
    except HTTPException:
        raise
    except Exception as error:
        logger.exception(f"Error uploading document: {error}")
        raise HTTPException(
            status_code=500,
            detail="Document upload failed"
        )