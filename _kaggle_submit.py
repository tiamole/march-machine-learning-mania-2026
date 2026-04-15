"""Submit prediction to Kaggle March Machine Learning Mania 2026.

Uses the Kaggle API with Bearer token authentication.
"""
import os
import sys
import json
import time

# --- Configuration ---
TOKEN = os.environ.get("KAGGLE_API_TOKEN", "KGAT_59ca5384a1886c676caed6827e05605e")
COMPETITION = "march-machine-learning-mania-2026"
SUBMISSION_FILE = os.path.join(os.path.dirname(__file__), "output", "submissions", "submission_prometheus.csv")
MESSAGE = "PROMETHEUS v2.0 - All 4 pipelines ACTIVE (ML+NN+GNN+ACO). Women GNN NaN fix. Mean CV Brier 0.1700"

try:
    import requests
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "requests", "-q"])
    import requests

BASE = "https://www.kaggle.com/api/v1"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}

def main():
    # 1. Verify file exists
    if not os.path.isfile(SUBMISSION_FILE):
        print(f"ERROR: Submission file not found: {SUBMISSION_FILE}")
        sys.exit(1)
    file_size = os.path.getsize(SUBMISSION_FILE)
    print(f"Submission file: {SUBMISSION_FILE}")
    print(f"File size: {file_size:,} bytes")

    # 2. Test authentication
    print("\n[1/4] Testing authentication...")
    r = requests.get(f"{BASE}/competitions/list", headers=HEADERS, params={"search": "march-machine-learning"})
    if r.status_code != 200:
        print(f"Auth failed (HTTP {r.status_code}): {r.text[:500]}")
        sys.exit(1)
    comps = r.json()
    print(f"  Auth OK - found {len(comps)} competition(s)")
    for c in comps:
        print(f"    - {c.get('ref', '?')} (deadline: {c.get('deadline', '?')})")

    # 3. Submit via multipart form upload (simpler approach)
    print("\n[2/3] Uploading and submitting...")
    file_name = os.path.basename(SUBMISSION_FILE)

    with open(SUBMISSION_FILE, "rb") as f:
        # Try direct multipart submission
        r = requests.post(
            f"{BASE}/competitions/submissions/submit/{COMPETITION}",
            headers={"Authorization": f"Bearer {TOKEN}"},
            files={"file": (file_name, f, "text/csv")},
            data={"submissionDescription": MESSAGE},
        )

    print(f"  Response: HTTP {r.status_code}")
    if r.status_code == 200:
        result = r.json()
        print(f"  SUBMITTED SUCCESSFULLY!")
        print(f"  {json.dumps(result, indent=2)}")
    else:
        # If multipart doesn't work, try the blob upload flow
        print(f"  Multipart failed, trying blob upload flow...")
        print(f"  Response: {r.text[:300]}")

        # Try various endpoint patterns for getting upload URL
        last_modified = int(os.path.getmtime(SUBMISSION_FILE))
        endpoints = [
            f"{BASE}/competitions/submissions/url/{COMPETITION}/{file_name}/{file_size}/{last_modified}",
            f"{BASE}/competitions/{COMPETITION}/submissions/url/{file_name}/{file_size}/{last_modified}",
            f"https://www.kaggle.com/api/v1/blobs/upload",
        ]
        
        upload_url = None
        token_str = None
        for ep in endpoints:
            print(f"\n  Trying: {ep[:80]}...")
            if "blobs" in ep:
                with open(SUBMISSION_FILE, "rb") as f:
                    r2 = requests.post(ep, headers=HEADERS, files={"file": (file_name, f, "text/csv")})
            else:
                r2 = requests.post(ep, headers=HEADERS)
            print(f"  -> HTTP {r2.status_code}")
            if r2.status_code == 200:
                try:
                    data = r2.json()
                    print(f"  -> {json.dumps(data, indent=2)[:300]}")
                    upload_url = data.get("createUrl", "")
                    token_str = data.get("token", "")
                    break
                except:
                    print(f"  -> {r2.text[:200]}")
        
        if upload_url and token_str:
            print(f"\n  Uploading to blob storage...")
            with open(SUBMISSION_FILE, "rb") as f:
                r3 = requests.put(upload_url, data=f, headers={"Content-Type": "application/octet-stream"})
            print(f"  Upload: HTTP {r3.status_code}")
            
            if r3.status_code in (200, 201):
                print(f"\n  Finalizing submission...")
                r4 = requests.post(
                    f"{BASE}/competitions/submissions/submit/{COMPETITION}",
                    headers=HEADERS,
                    json={"blobFileTokens": token_str, "submissionDescription": MESSAGE},
                )
                print(f"  Submit: HTTP {r4.status_code}")
                if r4.status_code == 200:
                    print(f"  SUBMITTED SUCCESSFULLY!")
                    print(f"  {json.dumps(r4.json(), indent=2)}")
                else:
                    print(f"  Failed: {r4.text[:300]}")
        else:
            print("\n  ERROR: Could not obtain upload URL from any endpoint.")
            print("  Will fall back to kaggle CLI approach.")
            sys.exit(1)

    # Check submission status
    print("\n[3/3] Checking submission status (waiting 10s)...")
    time.sleep(10)
    r = requests.get(
        f"{BASE}/competitions/submissions/list/{COMPETITION}",
        headers=HEADERS,
    )
    if r.status_code == 200:
        subs = r.json()
        if subs:
            latest = subs[0]
            print(f"\nLatest submission:")
            print(f"  Status:       {latest.get('status', '?')}")
            print(f"  Public Score: {latest.get('publicScore', 'pending')}")
            print(f"  Description:  {latest.get('description', '?')}")
            print(f"  Date:         {latest.get('date', '?')}")
            print(f"  File:         {latest.get('fileName', '?')}")
    else:
        print(f"Could not fetch submissions: HTTP {r.status_code}")

    print("\nDone!")


if __name__ == "__main__":
    main()
