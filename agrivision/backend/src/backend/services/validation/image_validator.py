from loguru import logger as log
from fastapi import UploadFile
import os
import mimetypes
from pathlib import Path
from PIL import Image
from PIL import Image, UnidentifiedImageError

class Image_Validator:
    FILES_EXTENSION_ALLOWED = [
    '.png',
    '.jpg',
    '.jpeg',
    '.webp'
    ]
    MME_EXTENSTION_ALLWOD = [
        'image/png' , 'image/jpeg' , ' image/webp'
    ]
    MAX_SIZE_IMAGE = 10
    MIN_LARGE = 224
    MIN_LANG = 224
    MAX_LARG = 4096
    MAX_LANG = 4096
    # validator extension and remove element different of extension allowd
    @classmethod
    def validation_extension(self,files_path: list[UploadFile])->list[UploadFile]:
        try:
            # validat the extension
            files_path_filter= []
            for images in files_path:
                # method splitext split the pathname into a pair
                split_tup = os.path.splitext(images.filename or "")
                files_extension = split_tup[1].lower()
                if files_extension  in self.FILES_EXTENSION_ALLOWED:
                   files_path_filter.append(images)
                else:
                    log.warning(f"images {images.filename} not supported files  ")
            return files_path_filter
        except RuntimeError as error:
            log.error(f"error when vlidation the extension of the image {error}")
            raise RuntimeError(f"eroor on the extenrsion of the files")
   
    #validator for the MME validation
    @classmethod
    def mme_validation(cls,file_path: list[UploadFile])->list[UploadFile]:
        try:
          files_path_filter= []
          for image_path in file_path:
              mime_types = image_path.content_type
              if mime_types  in cls.MME_EXTENSTION_ALLWOD:
                  files_path_filter.append(image_path)
              else:
                   log.warning(
                    f"Invalid extension: {image_path.filename}"
                )
          return files_path_filter
        except RuntimeError as error:
            log.error(f"mme type error {error}")
            raise RuntimeError(f"error when try to process the mme type")
    # here we check the size of the images 
    @classmethod
    def size_validation(cls,file_path:list[UploadFile])->list[UploadFile]:
        image_filter = []
        try:
         for image_path in file_path:
             byte =  image_path.size
             if byte is None:
                 log.warning(f"Cannot determine size: {image_path.filename}")
                 continue
             if byte == 0:
                  log.warning(f"Empty image: {image_path.filename}")
                  continue
             mega_byte = (byte /1024) / 1024
             if (mega_byte <= cls.MAX_SIZE_IMAGE):
                 log.success(f"the files is under 10 mb {image_path.filename}")
                 image_filter.append(image_path)
             else:
                log.warning(f"File exceeds 10 MB: {image_path.filename}")

         return image_filter

        except Exception as error:
            log.error(f"error when chek the size of files {error}")
            raise Exception(f"error when check the size of images")
    # here we check if really the images is images
    @classmethod
    def integrity_validation(cls,file_path:list[UploadFile])->list[UploadFile]:
            filter_images = []
            for image_path in file_path:
                try:
                    with Image.open(image_path.file) as image:
                      image.verify()
                    image_path.file.seek(0)
                    with Image.open(image_path.file) as images:
                       images.load()
                    image_path.file.seek(0)
                    filter_images.append(image_path)
                except (UnidentifiedImageError, OSError, ValueError) as error:
                                log.warning(
                                    f"Invalid image: {image_path.filename} - {error}"
                                )
                                image_path.file.seek(0)
                                continue
            return filter_images
    # know we check the dimension of the images
    @classmethod
    def image_dimensions_validation(cls,files_path:list[UploadFile])->list[UploadFile]:
        filter_images = []
        for image_path in files_path:
            try:
                with Image.open(image_path.file) as images:
                     size = images.size
                if (cls.MIN_LARGE <= size[0] <= cls.MAX_LARG and cls.MIN_LANG <= size[1] <= cls.MAX_LANG):
                    filter_images.append(image_path)
            except (OSError , ValueError) as error:
                log.warning(f"Invalid Dimension : {image_path.filename} - {error}")
                continue
            finally:
                image_path.file.seek(0)
        return filter_images



       
