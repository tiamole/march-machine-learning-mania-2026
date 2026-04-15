import requests, json

token = 'KGAT_59ca5384a1886c676caed6827e05605e'
headers = {'Authorization': f'Bearer {token}'}

# Get competition details
url = 'https://www.kaggle.com/api/v1/competitions/list'
resp = requests.get(url, headers=headers, params={'search': 'march-machine-learning-mania-2026'})
for c in resp.json():
    title = c.get('title', '')
    deadline = c.get('deadline', '')
    print(f"Title: {title}")
    print(f"Deadline: {deadline}")
    for k, v in c.items():
        if k not in ('title', 'ref', 'description'):
            print(f"  {k}: {v}")
    print()
