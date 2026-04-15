import pandas as pd

s1 = pd.read_csv('data/SampleSubmissionStage1.csv')
s2 = pd.read_csv('data/SampleSubmissionStage2.csv')

print(f"Stage 1: {s1.shape}, columns={list(s1.columns)}")
print(f"  ID sample: {s1.ID.iloc[:3].tolist()} ... {s1.ID.iloc[-3:].tolist()}")
seasons1 = sorted(set(int(x.split('_')[0]) for x in s1.ID))
print(f"  Seasons: {seasons1}")
print()

print(f"Stage 2: {s2.shape}, columns={list(s2.columns)}")
print(f"  ID sample: {s2.ID.iloc[:3].tolist()} ... {s2.ID.iloc[-3:].tolist()}")
seasons2 = sorted(set(int(x.split('_')[0]) for x in s2.ID))
print(f"  Seasons: {seasons2}")

# Check existing Stage 1 submission
import os
existing = 'output/submissions/submission_stage1_r2_v303.csv'
if os.path.exists(existing):
    e = pd.read_csv(existing)
    print(f"\nExisting R2 Stage 1 sub: {e.shape}")
