from fastapi import FastAPI
from loguru import logger as log
from backend.api.router.Images import router as upload_router
from datetime import datetime
from backend.api.router.Images import router
from backend.Settings import Settings
class ApiGateway:
    # ASGI ---(http)---> Uvicorn -----> Startless ----> FastApi
    # Startless is an ASGI framework that provides all web application
    # * CORS , middleware, request/response handling
    # * WebSockets
    # * Server lifecycle management
    # * Background tasks
    # * Static files, sessions, etc.
    """
    ASGI stands for Asynchronous Server Gateway Interface. It’s not a Python library — it’s a protocol, or in plain English, a standard for how web servers talk to Python apps
    Client sends an HTTP request to the web server (Uvicorn).
    1- Uvicorn translates the raw HTTP request into an ASGI message and forwards it to the app.
    2- Starlette / FastAPI receive the ASGI request, process it (e.g., query a database, run logic, etc.), and prepare a response.
    3- The framework returns an ASGI response back to Uvicorn.
    4- Uvicorn converts that back to a standard HTTP response and sends it to the client.
    5- 🎉 The client receives the final response
    """
    def log_function(func):
       def wrapper(*args,**kwargs):
          log.info(f"the api gateway has been invokend")
          return func(*args,**kwargs)
       return wrapper
    @log_function
    @staticmethod
    def create_app(settings: Settings)->FastAPI:
        try:
         app = FastAPI(
            title=settings.APP_NAME,
            version=settings.APP_VERSION,
            debug=settings.DEBUG
         )
         app.include_router(router)
         return app
        except RuntimeError as error:
            log.error(f"error when create the application ")