import requests
from datetime import datetime, timezone

token = 'KGAT_59ca5384a1886c676caed6827e05605e'
headers = {'Authorization': f'Bearer {token}'}
url = 'https://www.kaggle.com/api/v1/competitions/submissions/list/march-machine-learning-mania-2026'

resp = requests.get(url, headers=headers, params={'page': 1})
subs = resp.json()

today = datetime.now(timezone.utc).strftime('%Y-%m-%d')
today_subs = [s for s in subs if s.get('date', '').startswith(today)]
print(f"Today ({today}): {len(today_subs)} submissions so far")
print(f"Max daily: 5")
print(f"Remaining: {5 - len(today_subs)}")
for s in today_subs:
    d = s.get('date', '')
    fn = s.get('fileName', '')
    st = s.get('status', '')
    sc = s.get('publicScore', '')
    print(f"  {d} | {fn} | status={st} | score={sc}")
