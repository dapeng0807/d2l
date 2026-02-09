import csv
import filecmp


def tce_to_csv(input_path, output_path):
    """
    将 TreasureClassEx.txt 转换为 CSV 文件。
    使用制表符分隔，保留原始字段（包括带引号的）。
    """
    with open(input_path, 'r', encoding='utf-8', newline='') as fin, \
            open(output_path, 'w', encoding='utf-8', newline='') as fout:

        writer = csv.writer(fout, delimiter=',', quotechar='"', quoting=csv.QUOTE_MINIMAL)

        for line_num, line in enumerate(fin, 1):
            line = line.rstrip('\r\n')
            if not line.strip():
                continue  # 跳过空行

            fields = line.split('\t')

            if len(fields) != 18:
                raise ValueError(f"Line {line_num}: Expected 18 fields, got {len(fields)}\nLine: {repr(line)}")

            writer.writerow(fields)


def csv_to_tce(input_path, output_path):
    """
    将 CSV 文件还原为 TreasureClassEx.txt 格式。
    读取 CSV（逗号分隔），输出为制表符分隔的文本。
    """
    with open(input_path, 'r', encoding='utf-8', newline='') as fin, \
            open(output_path, 'w', encoding='utf-8', newline='') as fout:

        reader = csv.reader(fin, delimiter=',', quotechar='"')

        for row in reader:
            if len(row) == 0:
                continue
            if len(row) != 18:
                raise ValueError(f"CSV row has {len(row)} fields, expected 18: {row}")

            # 写出时用 \t 连接，不额外加引号（原始文件只有必要时才引号）
            # 但为了安全，我们直接 join，因为原始字段可能含逗号，但 CSV 已正确解析
            fout.write('\t'.join(row) + '\n')


def compare_tce_files(file1, file2):
    """
    比较两个 TCE 文件是否完全相同（逐字节）。
    """
    return filecmp.cmp(file1, file2, shallow=False)


# -------------------------
# 示例使用（可选）
# -------------------------
if __name__ == "__main__":
    import sys

    input_tce = "E:\game\Diablo II Resurrected\存档backup\mod\屏蔽物品 修改爆率\\TreasureClassEx.txt"
    csv_file = "E:\game\Diablo II Resurrected\存档backup\mod\屏蔽物品 修改爆率\\output.csv"
    regenerated_tce = "E:\game\Diablo II Resurrected\存档backup\mod\屏蔽物品 修改爆率\\regenerated.txt"

    # Step 1: TCE -> CSV
    tce_to_csv(input_tce, csv_file)
    print(f"Converted {input_tce} to {csv_file}")

    # Step 2: CSV -> TCE
    csv_to_tce(csv_file, regenerated_tce)
    print(f"Regenerated TCE to {regenerated_tce}")

    # Step 3: Compare
    if compare_tce_files(input_tce, regenerated_tce):
        print("✅ Round-trip successful: files are identical.")
    else:
        print("❌ Files differ after round-trip!")