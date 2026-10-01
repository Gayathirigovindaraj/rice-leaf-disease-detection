"""
Print first and last 3 rows of every inferred season block from rbsd.csv.
"""

import pandas as pd

def print_blocks():
    df = pd.read_csv("data/raw/rbsd.csv")
    print(f"Total rows in rbsd.csv: {len(df)}")
    
    blocks = [
        (0, "Block 0 (2019 Kharif inferred)", 0, 21),
        (1, "Block 1 (2019 Rabi inferred)", 22, 38),
        (2, "Block 2 (2021 Kharif inferred)", 39, 56),
        (3, "Block 3 (2021 Rabi inferred)", 57, 73),
        (4, "Block 4 (2022 Kharif inferred)", 74, 91),
        (5, "Block 5 (2022 Rabi inferred)", 92, 108),
        (6, "Block 6 (2023 Kharif inferred)", 109, 126),
        (7, "Block 7 (2023 Rabi inferred)", 127, 143),
    ]
    
    for b_id, name, s, e in blocks:
        sub = df.iloc[s:e+1]
        print("=" * 80)
        print(f"=== {name}: Rows {s}..{e} (N={len(sub)}) ===")
        print("--- First 3 Rows ---")
        for idx in range(s, s + 3):
            row = df.iloc[idx]
            print(f"Row {idx:3d} | PDI: {row['PDI']:6.2f} | A: {row['A']:6.2f} | Tmax: {row['tmax']:5.1f} | Tmin: {row['tmin']:5.1f} | RH: {row['RH']:5.1f} | RF: {row['RF']:6.1f} | WS: {row['WS']:4.1f} | PET: {row['PET']:4.1f}")
        print("--- Last 3 Rows ---")
        for idx in range(e - 2, e + 1):
            row = df.iloc[idx]
            print(f"Row {idx:3d} | PDI: {row['PDI']:6.2f} | A: {row['A']:6.2f} | Tmax: {row['tmax']:5.1f} | Tmin: {row['tmin']:5.1f} | RH: {row['RH']:5.1f} | RF: {row['RF']:6.1f} | WS: {row['WS']:4.1f} | PET: {row['PET']:4.1f}")

if __name__ == "__main__":
    print_blocks()
