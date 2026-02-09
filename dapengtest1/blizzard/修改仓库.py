# fix_inventory_v2.py
import re


def count_columns(line):
    return len(line.split('\t'))


def main():
    input_file = "E:\game\Diablo II Resurrected\Mods\stash\stash.mpq\data\global\excel\inventory1.txt"
    output_file = "E:\game\Diablo II Resurrected\Mods\stash\stash.mpq\data\global\excel\inventory_fixed.txt"
    TARGET_PAGES = 8

    with open(input_file, 'r', encoding='utf-8') as f:
        lines = [line.rstrip('\r\n') for line in f.readlines()]

    max_cols = max(count_columns(line) for line in lines if line.strip())
    print(f"📏 最大列数: {max_cols}")

    # 尝试查找或修复 Expansion 行
    fixed_lines = []
    template_line = None
    existing_pages = set()
    found_valid_expansion = False

    for i, line in enumerate(lines):
        if not line.strip():
            fixed_lines.append(line)
            continue

        parts = line.split('\t')
        # 情况1: 第一列是 "Expansion" → 正常
        if parts[0] == "Expansion" and len(parts) >= 2:
            name = parts[1]
            if name.startswith("Big Bank Page "):
                try:
                    page_num = int(name.split()[-1])
                    existing_pages.add(page_num)
                    if page_num == 1:
                        template_line = line
                    found_valid_expansion = True
                except:
                    pass
            fixed_lines.append(line)
        # 情况2: 第一列是 "ExpansionBig Bank Page X" → 需要修复
        elif parts[0].startswith("ExpansionBig Bank Page "):
            full = parts[0]
            # 提取页码
            match = re.search(r'ExpansionBig Bank Page\s+(\d+)', full)
            if match:
                page_num = int(match.group(1))
                rest = parts[1:]  # 剩下的字段
                new_parts = ["Expansion", f"Big Bank Page {page_num}"] + rest
                new_line = '\t'.join(new_parts)
                # 补齐到 max_cols
                while len(new_parts) < max_cols:
                    new_parts.append("-1")
                new_line = '\t'.join(new_parts[:max_cols])

                existing_pages.add(page_num)
                if page_num == 1:
                    template_line = new_line
                found_valid_expansion = True
                fixed_lines.append(new_line)
                print(f"🔧 修复了第 {i + 1} 行: Big Bank Page {page_num}")
            else:
                fixed_lines.append(line)
        else:
            fixed_lines.append(line)

    if not found_valid_expansion:
        print("❌ 未找到任何有效的 'Expansion\\tBig Bank Page' 行！")
        print("   请确保至少有一行格式为: Expansion<tab>Big Bank Page 1<tab>...")
        return

    if not template_line:
        # 如果有其他页面，用任意一个作为模板
        for line in fixed_lines:
            if line.startswith("Expansion\tBig Bank Page "):
                template_line = line
                break
        if not template_line:
            print("❌ 找不到可用模板行。")
            return

    print(f"✅ 现有页面: {sorted(existing_pages)}")

    # 生成缺失页面
    new_lines = []
    for n in range(1, TARGET_PAGES + 1):
        if n not in existing_pages:
            parts = template_line.split('\t')
            parts[1] = f"Big Bank Page {n}"
            while len(parts) < max_cols:
                parts.append("-1")
            new_line = '\t'.join(parts[:max_cols])
            new_lines.append(new_line)
            print(f"➕ 添加: Big Bank Page {n}")

    # 写入 ANSI 文件
    with open(output_file, 'w', encoding='windows-1252', newline='\r\n') as f:
        for line in fixed_lines:
            f.write(line + '\r\n')
        if new_lines:
            f.write('\r\n')
            for line in new_lines:
                f.write(new_line + '\r\n')

    print(f"\n🎉 已生成: {output_file}")
    print("📌 编码: ANSI (Windows-1252)，可直接用于 Diablo II。")


if __name__ == "__main__":
    main()