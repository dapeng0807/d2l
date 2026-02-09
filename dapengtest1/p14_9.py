import os
import random
import torch
from d2l import torch as d2l

#@save
d2l.DATA_HUB['wikitext-2'] = (
    'https://s3.amazonaws.com/research.metamind.io/wikitext/'
    'wikitext-2-v1.zip', '3c914d17d80b1459be871a5039ac23e752a53cbe')


#@save
def _read_wiki(data_dir):
    file_name = os.path.join(data_dir, 'wiki.train.tokens')
    with open(file_name, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    # 大写字母转换为小写字母
    paragraphs = [line.strip().lower().split(' . ')
                  for line in lines if len(line.split(' . ')) >= 2]
    random.shuffle(paragraphs)
    return paragraphs


#@save
def _get_next_sentence(sentence, next_sentence, paragraphs):
    if random.random() < 0.5:
        is_next = True
    else:
        # paragraphs是三重列表的嵌套
        next_sentence = random.choice(random.choice(paragraphs))
        is_next = False
    return sentence, next_sentence, is_next


#@save
# 这个函数的作用是从给定的段落中生成用于下一句预测（Next Sentence Prediction, NSP） 任务的数据。
# paragraph 是之前文章split出来的段落，上下是连续的，比如有3个段落1,2,3，则(1,2),(2,3)分别构成两个样本
# _get_next_sentence有50%的几率变成一个负样本
def _get_nsp_data_from_paragraph(paragraph, paragraphs, vocab, max_len):
    nsp_data_from_paragraph = []
    for i in range(len(paragraph) - 1):
        tokens_a, tokens_b, is_next = _get_next_sentence(
            paragraph[i], paragraph[i + 1], paragraphs)
        # 考虑1个'<cls>'词元和2个'<sep>'词元
        if len(tokens_a) + len(tokens_b) + 3 > max_len:
            continue
        #举例
        # tokens=['<cls>', 'bedell', 'decided', 'not', 'to', 'seek', 'reelection', 'in', '1986', 'after', 'contracting', '<unk>', 'disease', 'from', 'a', 'tick', 'bite', '<sep>', 'since', 'then', ',', 'he', 'has', 'founded', 'a', 'center', 'for', 'alternative', 'medicine', 'and', 'is', 'a', 'noted', 'advocate', 'of', 'health', 'freedom', '<sep>']
        # segments = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        tokens, segments = d2l.get_tokens_and_segments(tokens_a, tokens_b)
        nsp_data_from_paragraph.append((tokens, segments, is_next))
    return nsp_data_from_paragraph


#@save
# 这个函数是用于实现遮蔽语言模型（Masked Language Model, MLM） 任务的数据预处理，
# 作用是对输入的 token 序列进行随机遮蔽或替换，
# 生成模型训练所需的输入和对应的预测目标。
# 如输入：['<cls>', 'in', '44', 'games', 'pitched', 'for', 'the', '1969', 'california', 'angels', ',', 'wilhelm', 'had', 'a', '2', '@.@', '47', 'era', ',', 'ten', 'saves', 'and', 'a', '5', '–', '7', 'record', '<sep>', 'he', 'felt', 'that', 'myles', 'and', 'owen', '"', 'stole', 'the', 'show', '"', 'as', 'gwen', 'and', 'rhys', 'believing', 'that', '"', 'there', "'s", 'a', 'definite', 'spark', 'between', 'these', 'two', 'that', 'sets', 'their', 'moments', 'apart', '<sep>']
# 替换15%，9个为
#['<cls>', 'in', '44', 'games', 'pitched', '<mask>', 'the', '1969', 'california', 'angels', ',', '<mask>', 'had', 'a', '2', '@.@', '<mask>', '<mask>', ',', 'ten', 'saves', 'and', 'a', '5', '–', '7', 'record', '<sep>', 'he', 'felt', 'that', 'myles', 'and', 'owen', '<mask>', 'stole', 'the', '<mask>', '"', 'as', 'gwen', 'and', 'rhys', '<mask>', 'that', '"', 'there', "'s", 'a', 'definite', 'spark', 'between', 'these', 'two', '<mask>', 'sets', 'their', 'moments', 'apart', '<sep>']
# 这个替换中 [(54, 'that'), (17, 'era'), (37, 'show'), (43, 'believing'), (16, '47'), (21, 'and'), (11, 'wilhelm'), (5, 'for'), (34, '"')] 。第5为for被替换为mask
def _replace_mlm_tokens(tokens, candidate_pred_positions, num_mlm_preds,
                        vocab):
    # 为遮蔽语言模型的输入创建新的词元副本，其中输入可能包含替换的“<mask>”或随机词元
    mlm_input_tokens = [token for token in tokens]
    pred_positions_and_labels = []
    # 打乱后用于在遮蔽语言模型任务中获取15%的随机词元进行预测
    random.shuffle(candidate_pred_positions)
    for mlm_pred_position in candidate_pred_positions:
        if len(pred_positions_and_labels) >= num_mlm_preds:
            break
        masked_token = None
        # 80%的时间：将词替换为“<mask>”词元
        if random.random() < 0.8:
            masked_token = '<mask>'
        else:
            # 10%的时间：保持词不变
            if random.random() < 0.5:
                masked_token = tokens[mlm_pred_position]
            # 10%的时间：用随机词替换该词
            else:
                masked_token = random.choice(vocab.idx_to_token)
        mlm_input_tokens[mlm_pred_position] = masked_token
        pred_positions_and_labels.append(
            (mlm_pred_position, tokens[mlm_pred_position]))
    return mlm_input_tokens, pred_positions_and_labels


#@save
# 这个函数是遮蔽语言模型（MLM）数据处理流程的关键部分，
# 用于从原始 token 序列生成 MLM 任务所需的模型输入、预测位置和标签。
# 它是 BERT 预训练流程中连接原始文本与模型训练数据的重要环节。
def _get_mlm_data_from_tokens(tokens, vocab):
    candidate_pred_positions = []
    # tokens是一个字符串列表
    for i, token in enumerate(tokens):
        # 在遮蔽语言模型任务中不会预测特殊词元
        if token in ['<cls>', '<sep>']:
            continue
        candidate_pred_positions.append(i)
    # 遮蔽语言模型任务中预测15%的随机词元
    num_mlm_preds = max(1, round(len(tokens) * 0.15))
    mlm_input_tokens, pred_positions_and_labels = _replace_mlm_tokens(
        tokens, candidate_pred_positions, num_mlm_preds, vocab)
    pred_positions_and_labels = sorted(pred_positions_and_labels,
                                       key=lambda x: x[0])
    pred_positions = [v[0] for v in pred_positions_and_labels]
    mlm_pred_labels = [v[1] for v in pred_positions_and_labels]
    return vocab[mlm_input_tokens], pred_positions, vocab[mlm_pred_labels]


#@save
# 这个函数的作用是对 BERT 模型的输入数据进行填充（padding）处理，
# 确保所有样本具有统一的长度，以满足批量训练的要求。
# 它是 BERT 预训练数据预处理的最后一步，主要处理 MLM（遮蔽语言模型）和 NSP（下一句预测）任务的输入格式。
def _pad_bert_inputs(examples, max_len, vocab):
    max_num_mlm_preds = round(max_len * 0.15)
    all_token_ids, all_segments, valid_lens, = [], [], []
    all_pred_positions, all_mlm_weights, all_mlm_labels = [], [], []
    nsp_labels = []
    for (token_ids, pred_positions, mlm_pred_label_ids, segments,
         is_next) in examples:
        all_token_ids.append(torch.tensor(token_ids + [vocab['<pad>']] * (
                max_len - len(token_ids)), dtype=torch.long))
        all_segments.append(torch.tensor(segments + [0] * (
                max_len - len(segments)), dtype=torch.long))
        # valid_lens不包括'<pad>'的计数
        valid_lens.append(torch.tensor(len(token_ids), dtype=torch.float32))
        all_pred_positions.append(torch.tensor(pred_positions + [0] * (
                max_num_mlm_preds - len(pred_positions)), dtype=torch.long))
        # 填充词元的预测将通过乘以0权重在损失中过滤掉
        all_mlm_weights.append(
            torch.tensor([1.0] * len(mlm_pred_label_ids) + [0.0] * (
                    max_num_mlm_preds - len(pred_positions)),
                         dtype=torch.float32))
        all_mlm_labels.append(torch.tensor(mlm_pred_label_ids + [0] * (
                max_num_mlm_preds - len(mlm_pred_label_ids)), dtype=torch.long))
        nsp_labels.append(torch.tensor(is_next, dtype=torch.long))
    return (all_token_ids, all_segments, valid_lens, all_pred_positions,
            all_mlm_weights, all_mlm_labels, nsp_labels)


#@save
class _WikiTextDataset(torch.utils.data.Dataset):
    def __init__(self, paragraphs, max_len):
        # 输入paragraphs[i]是代表段落的句子字符串列表；
        # 而输出paragraphs[i]是代表段落的句子列表，其中每个句子都是词元列表
        # 第一层是所有的段落list，第二层是段落（也是list是 句子的list），第三层是句子 单词的list<string>
        paragraphs = [d2l.tokenize(
            paragraph, token='word') for paragraph in paragraphs]
        #去掉外面两层list
        sentences = [sentence for paragraph in paragraphs
                     for sentence in paragraph]
        # 构建此表，小于min_freq不要， reserved_tokens表示这些强制是词表
        self.vocab = d2l.Vocab(sentences, min_freq=5, reserved_tokens=[
            '<pad>', '<mask>', '<cls>', '<sep>'])
        # examples 构造预测任务的数据， 如果一个段落有连续的句子1，句子2，句子3。则（句子1，句子2），（句子2，句子3）是两个样本
        examples = []
        for paragraph in paragraphs:
            examples.extend(_get_nsp_data_from_paragraph(
                paragraph, paragraphs, self.vocab, max_len))
        # 获取遮蔽语言模型任务的数据，把（句子1，句子2）这样的样本，屏蔽少量数据
        examples = [(_get_mlm_data_from_tokens(tokens, self.vocab)
                     + (segments, is_next))
                    for tokens, segments, is_next in examples]
        # 填充输入
        (self.all_token_ids, self.all_segments, self.valid_lens,
         self.all_pred_positions, self.all_mlm_weights,
         self.all_mlm_labels, self.nsp_labels) = _pad_bert_inputs(
            examples, max_len, self.vocab)

    def __getitem__(self, idx):
        return (self.all_token_ids[idx], self.all_segments[idx],
                self.valid_lens[idx], self.all_pred_positions[idx],
                self.all_mlm_weights[idx], self.all_mlm_labels[idx],
                self.nsp_labels[idx])

    def __len__(self):
        return len(self.all_token_ids)


#@save
def load_data_wiki(batch_size, max_len):
    """加载WikiText-2数据集"""
    num_workers = d2l.get_dataloader_workers()
    data_dir = d2l.download_extract('wikitext-2', 'wikitext-2')
    paragraphs = _read_wiki(data_dir)
    train_set = _WikiTextDataset(paragraphs, max_len)
    train_iter = torch.utils.data.DataLoader(train_set, batch_size,
                                             shuffle=True, num_workers=1)
    return train_iter, train_set.vocab


if __name__ == '__main__':
    batch_size, max_len = 512, 64
    train_iter, vocab = load_data_wiki(batch_size, max_len)
    print(1)
    for (tokens_X, segments_X, valid_lens_x, pred_positions_X, mlm_weights_X,
         mlm_Y, nsp_y) in train_iter:
        print(2)
        print(tokens_X.shape, segments_X.shape, valid_lens_x.shape,
              pred_positions_X.shape, mlm_weights_X.shape, mlm_Y.shape,
              nsp_y.shape)
        break
