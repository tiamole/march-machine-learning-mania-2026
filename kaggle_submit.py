"""Submit prediction to Kaggle March Machine Learning Mania 2026.

Uses kagglesdk directly with KAGGLE_API_TOKEN Bearer authentication,
bypassing the kaggle CLI's old authenticate() which requires username/key.

Usage:
  python kaggle_submit.py                # Submit Stage 1 (default — competition scores S1 now)
  python kaggle_submit.py --stage 2      # Submit Stage 2
  python kaggle_submit.py --stage both   # Submit both stages
"""
import os
import sys
import json
import time
import argparse

# --- Configuration ---
os.environ["KAGGLE_API_TOKEN"] = os.environ.get(
    "KAGGLE_API_TOKEN", "KGAT_59ca5384a1886c676caed6827e05605e"
)
COMPETITION = "march-machine-learning-mania-2026"
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "submissions")

STAGE_FILES = {
    "1": ("submission_stage1_prometheus.csv",
          "PROMETHEUS v2.0 Stage 1 — Full 4-Pipeline (ML+NN+GNN+ACO) 2022-2025"),
    "2": ("submission_prometheus.csv",
          "PROMETHEUS v2.0 Stage 2 — Full 4-Pipeline (ML+NN+GNN+ACO) 2026 Tournament"),
}


def submit_file(filepath: str, message: str):
    """Submit a single file to Kaggle."""
    if not os.path.isfile(filepath):
        print(f"ERROR: File not found: {filepath}")
        return False

    file_size = os.path.getsize(filepath)
    basename = os.path.basename(filepath)
    print(f"\nSubmission: {basename} ({file_size:,} bytes)")

    from kagglesdk.kaggle_client import KaggleClient
    from kagglesdk.kaggle_env import KaggleEnv
    from kagglesdk.competitions.types.competition_api_service import (
        ApiStartSubmissionUploadRequest,
        ApiCreateSubmissionRequest,
    )

    print("[1/3] Connecting to Kaggle API with Bearer token...")
    client = KaggleClient(env=KaggleEnv.PROD, verbose=False)

    print("[2/3] Starting submission upload...")
    upload_request = ApiStartSubmissionUploadRequest()
    upload_request.competition_name = COMPETITION
    upload_request.file_name = basename
    upload_request.content_length = file_size
    upload_request.last_modified_epoch_seconds = int(os.path.getmtime(filepath))

    upload_response = client.competitions.competition_api_client.start_submission_upload(
        upload_request
    )
    print(f"  Upload URL obtained, token: {upload_response.token[:30]}...")

    import requests
    with open(filepath, "rb") as f:
        r = requests.put(
            upload_response.create_url,
            data=f,
            headers={"Content-Type": "application/octet-stream"},
        )
    if r.status_code not in (200, 201):
        print(f"  Upload FAILED (HTTP {r.status_code}): {r.text[:300]}")
        return False
    print(f"  Upload complete (HTTP {r.status_code})")

    print("[3/3] Submitting to competition...")
    submit_request = ApiCreateSubmissionRequest()
    submit_request.competition_name = COMPETITION
    submit_request.blob_file_tokens = upload_response.token
    submit_request.submission_description = message

    submit_response = client.competitions.competition_api_client.create_submission(
        submit_request
    )
    print(f"  SUBMITTED SUCCESSFULLY!")
    if hasattr(submit_response, 'to_dict'):
        print(f"  Response: {json.dumps(submit_response.to_dict(), indent=2, default=str)}")

    # Check status
    print("\nWaiting 15s for scoring...")
    time.sleep(15)

    try:
        from kagglesdk.competitions.types.competition_api_service import (
            ApiListSubmissionsRequest,
        )
        list_req = ApiListSubmissionsRequest()
        list_req.competition_name = COMPETITION
        list_req.page = 1
        subs = client.competitions.competition_api_client.list_submissions(list_req)
        if subs and hasattr(subs, 'submissions') and subs.submissions:
            latest = subs.submissions[0]
            print(f"\nLatest submission:")
            for attr in ['status', 'public_score', 'description', 'date', 'file_name']:
                v = getattr(latest, attr, None)
                if v is not None:
                    print(f"  {attr}: {v}")
        elif isinstance(subs, list) and subs:
            latest = subs[0]
            print(f"\nLatest submission:")
            for attr in dir(latest):
                if not attr.startswith('_'):
                    v = getattr(latest, attr, None)
                    if v is not None and not callable(v):
                        print(f"  {attr}: {v}")
    except Exception as e:
        print(f"  Could not fetch submission status: {e}")

    return True


def main():
    parser = argparse.ArgumentParser(
        description="Submit PROMETHEUS predictions to Kaggle"
    )
    parser.add_argument(
        "--stage", choices=["1", "2", "both"], default="1",
        help="Stage to submit: 1 (2022-2025), 2 (2026), both"
    )
    args = parser.parse_args()

    stages = ["1", "2"] if args.stage == "both" else [args.stage]

    for stage in stages:
        filename, message = STAGE_FILES[stage]
        filepath = os.path.join(BASE_DIR, filename)
        print(f"\n{'='*60}")
        print(f"  Stage {stage} Submission")
        print(f"{'='*60}")
        submit_file(filepath, message)

    print("\nDone!")


if __name__ == "__main__":
    main()
