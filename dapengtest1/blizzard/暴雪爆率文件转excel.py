import csv


def tcx_to_csv(tcx_input_path, csv_output_path):
    """
    将TreasureClassEx文件转换为CSV格式
    :param tcx_input_path: 输入TreasureClassEx文件路径
    :param csv_output_path: 输出CSV文件路径
    """
    # 定义列名（与格式定义一致）
    columns = [
        "TreasureClass", "group", "level", "Picks", "Unique", "Set", "Rare", "Magic", "NoDrop",
        "Item1", "Prob1", "Item2", "Prob2", "Item3", "Prob3", "Item4", "Prob4", "Item5", "Prob5",
        "Item6", "Prob6", "Item7", "Prob7", "Item8", "Prob8", "Item9", "Prob9", "Item10", "Prob10",
        "*ItemProbSum", "*ItemProbTotal", "*TreasureClassDropChance", "firstLadderSeason",
        "lastLadderSeason", "noAlwaysSpawn", "*eol"
    ]

    # 读取TreasureClassEx文件并处理每行
    with open(tcx_input_path, 'r', encoding='utf-8') as tcx_file:
        lines = [line.rstrip('\n') for line in tcx_file if line.strip()]  # 去除空行和换行符

    # 转换为CSV行数据（处理空列）
    csv_rows = []
    for line in lines:
        # 按制表符分割，不足列数补空字符串
        parts = line.split('\t')
        # 确保列数与定义一致（多余部分截断，不足部分补空）
        if len(parts) > len(columns):
            parts = parts[:len(columns)]
        else:
            parts += [''] * (len(columns) - len(parts))
        csv_rows.append(parts)

    # 写入CSV文件
    with open(csv_output_path, 'w', encoding='utf-8', newline='') as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(columns)  # 写入表头
        writer.writerows(csv_rows)

    print(f"转换完成：{tcx_input_path} -> {csv_output_path}")


def csv_to_tcx(csv_input_path, tcx_output_path):
    """
    将CSV文件反转转换为TreasureClassEx格式
    :param csv_input_path: 输入CSV文件路径
    :param tcx_output_path: 输出TreasureClassEx文件路径
    """
    # 读取CSV文件
    with open(csv_input_path, 'r', encoding='utf-8') as csv_file:
        reader = csv.reader(csv_file)
        csv_data = list(reader)

    # 分离表头和数据行（跳过空行）
    header = csv_data[0]
    data_rows = [row for row in csv_data[1:] if any(cell.strip() for cell in row)]

    # 转换为TreasureClassEx格式（空值保留为空字符串，按制表符拼接）
    tcx_lines = []
    for row in data_rows:
        # 确保行数据长度与表头一致
        if len(row) > len(header):
            row = row[:len(header)]
        else:
            row += [''] * (len(header) - len(row))
        # 拼接制表符，写入行
        tcx_line = '\t'.join(row)
        tcx_lines.append(tcx_line)

    # 写入TreasureClassEx文件
    with open(tcx_output_path, 'w', encoding='utf-8', newline='') as tcx_file:
        tcx_file.write('\n'.join(tcx_lines))

    print(f"反转转换完成：{csv_input_path} -> {tcx_output_path}")


def compare_tcx_files(tcx_original_path, tcx_generated_path):
    """
    比较原始TreasureClassEx文件与反转生成的文件是否一致
    :param tcx_original_path: 原始文件路径
    :param tcx_generated_path: 生成文件路径
    :return: 布尔值（True=一致，False=不一致）
    """

    # 读取两个文件的内容（去除空行和首尾空格，统一换行符）
    def read_tcx_content(path):
        with open(path, 'r', encoding='utf-8') as f:
            lines = [line.strip('\n').rstrip() for line in f if line.strip()]
        return '\n'.join(lines)

    original_content = read_tcx_content(tcx_original_path)
    generated_content = read_tcx_content(tcx_generated_path)

    # 比较内容
    if original_content == generated_content:
        print("✅ 两个文件完全一致，转换无失真")
        return True
    else:
        print("❌ 两个文件不一致，存在差异")
        # 可选：输出差异位置（简化版）
        original_lines = original_content.split('\n')
        generated_lines = generated_content.split('\n')
        for i, (ol, gl) in enumerate(zip(original_lines, generated_lines)):
            if ol != gl:
                print(f"差异行 {i + 1}：")
                print(f"原始：{ol}")
                print(f"生成：{gl}")
                break
        return False


# 示例：完整流程（转换→反转→校验）
if __name__ == "__main__":
    # 文件路径（请根据实际情况修改）
    original_tcx = "E:\game\Diablo II Resurrected\存档backup\mod\屏蔽物品 修改爆率\\treasureclassex-normal.txt"
    temp_csv = "E:\game\Diablo II Resurrected\存档backup\mod\屏蔽物品 修改爆率\\treasureclassex-暗金100.csv"
    generated_tcx = "E:\game\Diablo II Resurrected\存档backup\mod\屏蔽物品 修改爆率\\treasureclassex--normal.txt"

    # 1. TreasureClassEx → CSV
    # tcx_to_csv(original_tcx, temp_csv)

    # 2. CSV → TreasureClassEx
    csv_to_tcx(temp_csv, generated_tcx)

    # 3. 校验一致性
    # compare_tcx_files(original_tcx, generated_tcx)