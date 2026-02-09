import pandas as pd

def modify_treasureclass_csv(input_path, output_path):
    """
    处理treasureclassex系列CSV文件：Picks列×3，NoDrop列设为0
    :param input_path: 输入文件路径（如'/mnt/treasureclassex_1.csv'）
    :param output_path: 输出文件路径（如'/mnt/treasureclassex_1_modified.csv'）
    """
    import numpy as np
    try:
        # 1. 读取CSV文件
        print(f"正在读取文件：{input_path}")
        df = pd.read_csv(input_path)
        print(f"文件读取成功，数据维度：{df.shape}（行：{df.shape[0]}, 列：{df.shape[1]}）")

        # 2. 检查目标列是否存在
        required_cols = ['Picks', 'NoDrop']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"文件缺少必要列：{', '.join(missing_cols)}，请检查列名")


        df['Unique'][1:] = pd.to_numeric(df['Unique'][1:], errors='coerce')
        df['Unique'][1:] = df['Unique'][1:] * 50


        df['Set'][1:] = pd.to_numeric(df['Set'][1:], errors='coerce')
        df['Set'][1:] = df['Set'][1:] * 20

        df['Rare'][1:] = pd.to_numeric(df['Rare'][1:], errors='coerce')
        df['Rare'][1:] = df['Rare'][1:] /4

        df['Magic'][1:] = pd.to_numeric(df['Magic'][1:], errors='coerce')
        df['Magic'][1:] = df['Magic'][1:] /4

        # 5. 保存处理后的文件
        df.to_csv(output_path, index=False, encoding='utf-8')
        print(f"处理后的文件已保存至：{output_path}")

        # 6. 验证结果（读取前5行关键列）
        saved_df = pd.read_csv(output_path)
        print(f"\n结果验证：保存文件的Picks和NoDrop列前5行：")
        print(saved_df[['Picks', 'NoDrop']].head())

        return True, "文件处理成功"

    except Exception as e:
        return False, f"文件处理失败：{str(e)}"

# ------------------- 脚本使用示例 -------------------
if __name__ == "__main__":
    # 替换为你的文件路径
    INPUT_FILE = "E:\game\Diablo II Resurrected\存档backup\mod\屏蔽物品 修改爆率/treasureclassex-版本1.csv"    # 输入文件路径
    OUTPUT_FILE = "E:\game\Diablo II Resurrected\存档backup\mod\屏蔽物品 修改爆率/treasureclassex-版本3.csv"  # 输出文件路径

    # 执行处理
    success, message = modify_treasureclass_csv(INPUT_FILE, OUTPUT_FILE)
    print(f"\n最终结果：{message}")