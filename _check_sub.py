"""Quick check of latest Kaggle submissions."""
import os
import requests

os.environ["KAGGLE_API_TOKEN"] = os.environ.get(
    "KAGGLE_API_TOKEN", "KGAT_59ca5384a1886c676caed6827e05605e"
)
token = os.environ["KAGGLE_API_TOKEN"]
headers = {"Authorization": f"Bearer {token}"}
url = "https://www.kaggle.com/api/v1/competitions/submissions/list/march-machine-learning-mania-2026"
resp = requests.get(url, headers=headers, params={"page": 1})
data = resp.json()

for s in data[:5]:
    ref = s["ref"]
    status = s["status"]
    score = s.get("publicScore", "")
    desc = s["description"][:80]
    fname = s["fileName"]
    err = s.get("errorDescription", "")
    print(f"ref={ref}  status={status}  score={score}  file={fname}")
    print(f"  desc: {desc}")
    if err:
        print(f"  ERROR: {err}")
    print()
