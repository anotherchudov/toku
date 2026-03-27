from abc import ABC, abstractmethod
from type_definitions.api import AskRequest, AskResponse


class BaseAskHandler(ABC):
    @abstractmethod
    def __init__(self, data_path: str):
        pass

    @abstractmethod
    def try_answer(self, request: AskRequest) -> AskResponse:
        pass
