from datetime import date
from pydantic import BaseModel
from typing import Literal

KbStatus = Literal["active", "deprecated"]

KbCategory = Literal[
    "plans",
    "pricing",
    "usage",
    "policy",
    "billing",
    "account",
    "support",
    "operations",
    "technical",
    "troubleshooting",
    "messaging",
    "ai-features",
    "data",
    "release-notes",
]


class KbItem(BaseModel):
    id: str
    title: str
    category: KbCategory
    status: KbStatus
    last_updated: str
    content: str
    tags: list[str]
