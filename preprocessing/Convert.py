import csv

# ---- CẤU HÌNH ----
input_csv = "C:\image processing and computer version\BTL\Source\DETECTPSandExtract\data\splits\input.csv"   # File CSV đầu vào
output_csv = "C:\image processing and computer version\BTL\Source\DETECTPSandExtract\data\splits\Valid.csv" # File CSV đầu ra

# ---- MAP TỪ CHỈ SỐ SANG NHÃN ----
posture_map = {
    0: "standing",
    1: "sitting"
}

hair_color_map = {
    2: "black",
    3: "brown",
    4: "blonde"
}

# ---- ĐỌC FILE & XỬ LÝ ----
rows_out = []
with open(input_csv, "r", encoding="utf-8") as f:
    reader = csv.reader(f)
    header = next(reader)  # Bỏ dòng header

    for row in reader:
        filename = row[0]
        labels = list(map(int, row[1:]))

        # Xác định posture
        posture = None
        for i in range(0, 2):
            if labels[i] == 1:
                posture = posture_map[i]
                break

        # Xác định hair color
        hair_color = None
        for i in range(2, 5):
            if labels[i] == 1:
                hair_color = hair_color_map[i]
                break

        rows_out.append([filename, posture, hair_color])

# ---- GHI RA FILE MỚI ----
with open(output_csv, "w", encoding="utf-8", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image", "posture", "hair_color"])
    writer.writerows(rows_out)

print(f"✅ Đã tạo file {output_csv} với {len(rows_out)} dòng.")
