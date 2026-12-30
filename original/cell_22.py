import tkinter as tk
from tkinter import filedialog
import pandas as pd

def pick_file(title="Select a file"):
    root = tk.Tk()
    root.withdraw()          # hide the empty tkinter window
    root.attributes('-topmost', True)  # bring dialog to front
    path = filedialog.askopenfilename(title=title)
    root.destroy()
    return path

print("Select allen_human_ephys_features.csv...")
allen_path = pick_file("Select allen_human_ephys_features.csv")
print(f"Selected: {allen_path}")

allen = pd.read_csv(allen_path)
print(f"Loaded {len(allen)} rows.")
allen.head()