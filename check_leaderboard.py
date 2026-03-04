"""Quick script to check our leaderboard position using Kaggle REST API with pagination."""
import os, requests

token = 'KGAT_59ca5384a1886c676caed6827e05605e'
headers = {'Authorization': f'Bearer {token}'}

all_teams = []
next_token = None

for page in range(1, 100):
    url = 'https://www.kaggle.com/api/v1/competitions/march-machine-learning-mania-2026/leaderboard'
    params = {}
    if next_token:
        params['pageToken'] = next_token
    
    resp = requests.get(url, headers=headers, params=params)
    if resp.status_code != 200:
        print(f"Page {page}: HTTP {resp.status_code}")
        # Try alternate URL format
        if page == 1:
            url2 = 'https://www.kaggle.com/api/i/competitions.CompetitionsService/GetLeaderboard'
            resp2 = requests.post(url2, headers=headers, json={'competitionName': 'march-machine-learning-mania-2026'})
            print(f"Alt URL: HTTP {resp2.status_code}")
            if resp2.status_code == 200:
                print(resp2.text[:500])
        break
    
    data = resp.json()
    
    if isinstance(data, dict):
        next_token = data.get('nextPageToken')
        submissions = data.get('submissions', data.get('teamSubmissions', []))
    elif isinstance(data, list):
        submissions = data
        next_token = None
    else:
        break
    
    if not submissions:
        # Maybe the data itself is the list
        if isinstance(data, dict) and 'teamId' in data:
            submissions = [data]
        else:
            break
    
    all_teams.extend(submissions)
    print(f"Page {page}: {len(submissions)} entries (total: {len(all_teams)}), nextToken: {bool(next_token)}")
    
    if not next_token:
        break

print(f"\nTotal leaderboard entries: {len(all_teams)}")

# Search for our team
for i, entry in enumerate(all_teams):
    name = entry.get('teamName', entry.get('team_name', ''))
    score = entry.get('score', '?')
    name_lower = str(name).lower()
    marker = ''
    if any(kw in name_lower for kw in ['fey', 'taiwo', 'feyijimi']):
        marker = ' <<< US!'
    # Print position for every team
    print(f"{i+1}. {name} = {score}{marker}")

# Summary
zero_count = sum(1 for e in all_teams if str(e.get('score', '')) in ('0.00000', '0.0', '0', '0E0'))
print(f"\nTeams with 0.00000: {zero_count}")
