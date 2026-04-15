import requests

token = 'KGAT_59ca5384a1886c676caed6827e05605e'
headers = {'Authorization': f'Bearer {token}'}
url = 'https://www.kaggle.com/api/v1/competitions/submissions/list/march-machine-learning-mania-2026'

page = 1
all_subs = []
while True:
    resp = requests.get(url, headers=headers, params={'page': page})
    if resp.status_code != 200:
        break
    subs = resp.json()
    if not subs:
        break
    all_subs.extend(subs)
    page += 1

print(f"Total submissions: {len(all_subs)}")
print()

# Find submissions with non-zero scores
scored = [s for s in all_subs if s.get('publicScore','') and s['publicScore'] != '0.00000']
print(f"--- Scored submissions (non-zero): {len(scored)} ---")
for s in scored:
    desc = s.get('description','') or ''
    err = s.get('errorDescription','') or ''
    print(f"  score={s['publicScore']}  status={s['status']}  file={s['fileName']}  date={s.get('date','')}")
    print(f"  desc: {desc[:120]}")
    if err:
        print(f"  ERROR: {err}")
    print()

# Specific search for 0.161
g161 = [s for s in all_subs if '0.161' in str(s.get('publicScore',''))]
print(f"--- Submissions with 0.161* score: {len(g161)} ---")
for s in g161:
    desc = s.get('description','') or ''
    print(f"  score={s['publicScore']}  file={s['fileName']}  desc={desc[:100]}")
