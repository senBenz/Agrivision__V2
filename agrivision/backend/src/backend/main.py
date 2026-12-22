from backend.factory.app_factory import ApiGateway
from backend.Settings import Settings

app = ApiGateway.create_app(settings=Settings.load_env())
