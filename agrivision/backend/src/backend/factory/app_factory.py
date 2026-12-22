from contextlib import asynccontextmanager

from fastapi import FastAPI
from sqlalchemy.orm import sessionmaker

from backend.api.router.analyses import router
from backend.db import create_tables, make_engine
from backend.repository.s3_bucket import PhotoStore
from backend.Settings import Settings


MAX_REQUEST_BYTES = 12 * 1024 * 1024  # one photo of 10 MB, plus the form around it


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

    @staticmethod
    def create_app(settings: Settings) -> FastAPI:
        @asynccontextmanager
        async def lifespan(app: FastAPI):
            engine = make_engine(settings.DATABASE_URL)
            create_tables(engine)
            store = PhotoStore(settings)
            store.ensure_bucket()
            app.state.sessions, app.state.store = sessionmaker(engine, expire_on_commit=False), store
            yield
            engine.dispose()

        app = FastAPI(title=settings.APP_NAME, version=settings.APP_VERSION, debug=settings.DEBUG, lifespan=lifespan,
                      max_body_size=MAX_REQUEST_BYTES)

        app.include_router(router)

        @app.get("/health")
        def health() -> dict:
            return {"status": "ok"}

        return app
