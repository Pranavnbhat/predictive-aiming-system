import csv
from pathlib import Path

data_path = Path(__file__).resolve().parent / "data.csv"


def save_data(duck_id, time, x, y, vx, vy):
    
    file_exists = data_path.exists() and data_path.stat().st_size > 0

    with open(data_path, "a", newline="") as file:

        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(["duck_id", "time", "x", "y", "vx", "vy"])

        writer.writerow([duck_id, time, x, y, vx, vy])
        

def current_pos(x, y, vx, vy,time):
        positions=[x, y, vx, vy,time]
        
        retrun positions