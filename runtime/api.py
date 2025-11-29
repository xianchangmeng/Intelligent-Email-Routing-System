from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel

from .router import EmailRouter

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

app = FastAPI(title="Symbolic Email Router")

router = EmailRouter(
    rules_path=DATA_DIR / "rules.json",
    centroids_path=DATA_DIR / "centroids.json",
)


class EmailIn(BaseModel):
    subject: str
    body: str
    sender: str | None = None


class RouteOut(BaseModel):
    route: str
    source: str
    symbolic_score: float
    intent: str | None


@app.post("/route", response_model=RouteOut)
def route_email(email: EmailIn):
    res = router.route_email(
        {
            "subject": email.subject,
            "body": email.body,
            "from": email.sender or "",
        }
    )
    return RouteOut(**res)