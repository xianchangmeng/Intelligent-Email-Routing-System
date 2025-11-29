from pathlib import Path
from .router import EmailRouter


def main():
    router = EmailRouter()

    examples = [
        {
            "subject": "Refund for wrong invoice amount",
            "body": "Hey, I was charged twice this month. Please refund one charge.",
            "from": "customer@example.com",
        },
        {
            "subject": "Job application for product manager",
            "body": "Dear HR, I am applying for the Product Manager position. See CV.",
            "from": "candidate@example.com",
        },
        {
            "subject": "App crashes on startup",
            "body": "Hi, the app crashes immediately after launching on my phone.",
            "from": "user@example.com",
        },
    ]

    for i, email in enumerate(examples, start=1):
        res = router.route_email(email)
        print(f"Email {i}:")
        print("  Subject:", email["subject"])
        print("  Route:  ", res["route"])
        print("  Source: ", res["source"])
        print("  Score:  ", res["symbolic_score"])
        print("  Intent: ", res["intent"])
        print("-" * 40)


if __name__ == "__main__":
    main()