# 原始的段落列表，每个段落包含多个句子
paragraphs = [
    ["这是第一段的第一句。", "这是第一段的第二句。"],
    ["这是第二段的第一句。", "这是第二段的第二句。", "这是第二段的第三句。"],
    ["这是第三段的第一句。"]
]

# 使用列表推导式将所有句子提取到一个列表中
sentences = [sentence for paragraph in paragraphs for sentence in paragraph]

print(sentences)





sentences2 = []
for paragraph in paragraphs:
    for sentence in paragraph:
        sentences2.append(sentence)

print(sentences2)


# 先展开，又合并，等于没有变化
print( [paragraph for paragraph in paragraphs])