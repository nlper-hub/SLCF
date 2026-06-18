import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaForMaskedLM


def mask_segments_by_keyword_bounds(
        attention_mask,
        bounds_batch,
        prob_batch,
        num_to_mask: int = 2
):
    """
    将每条样本中概率最低的 num_to_mask 个段落，在 attention_mask 中置为 0（屏蔽注意力），不改动 input_ids。
    """
    B, L = attention_mask.shape

    for b in range(B):
        mask = attention_mask[b]
        bounds = bounds_batch[b]
        probs = prob_batch[b]
        N = len(bounds)

        if N < 5:
            continue

        # 选出概率最低的若干段索引
        rm_idx = torch.topk(probs, k=min(num_to_mask, N), largest=False).indices.tolist()

        for k in rm_idx:
            s = bounds[k]
            e = bounds[k] - 1
            if e >= s and 0 <= s < L and 0 <= e < L:
                mask[s:e + 1] = 0  # 将 attention_mask 的该段设为 0

    return attention_mask


class RoBERTa_MLM(nn.Module):
    def __init__(self, args):
        super(RoBERTa_MLM, self).__init__()

        self.RoBERTa_MLM = RobertaForMaskedLM.from_pretrained('roberta-base')
        for param in self.RoBERTa_MLM.parameters():
            param.requires_grad = True

        self.vocab_size = args.vocab_size
        self.num_class = args.num_class
        self.dropout1 = nn.Dropout(args.dropout)
        self.dropout2 = nn.Dropout(args.dropout*2)
        self.alpha = getattr(args, "contrastive_alpha", 1.0)  # 对比学习权重，可在args中设定

    # def get_expl_reps(self, encoder_output, ref_indices):
    #     """
    #     从encoder_output提取四个解释的平均向量
    #     encoder_output: [B, L, H]
    #     ref_indices: list，每个元素是当前样本中</s>的位置列表
    #     返回: [B, 4, H]
    #     """
    #     all_expl_reps = []
    #     for b in range(len(ref_indices)):
    #         expl_reps = []
    #         # ref_indices[b] 里第0个是 arg1+arg2 后的 </s>，接下来每个解释后都有 </s>
    #         for j in range(1, len(ref_indices[b])):
    #             start = ref_indices[b][j - 1] + 1
    #             end = ref_indices[b][j]
    #             if end > start:
    #                 seg_vec = encoder_output[b][start:end].mean(dim=0)  # 平均池化
    #             else:
    #                 seg_vec = encoder_output[b][start]  # 退化情况取单个token
    #             expl_reps.append(seg_vec)
    #
    #         while len(expl_reps) < 4:
    #             expl_reps.append(torch.zeros_like(expl_reps[0]))
    #         # 只保留4个解释
    #         all_expl_reps.append(torch.stack(expl_reps[:4], dim=0))
    #
    #     return torch.stack(all_expl_reps, dim=0)  # [B, 4, H]

    def get_expl_reps(self, encoder_output, ref_indices, prob):
        """
        从encoder_output提取四个解释的平均向量，并根据prob选择概率最高的两个
        encoder_output: [B, L, H]
        ref_indices: list，每个元素是当前样本中</s>的位置列表
        prob: [B, 4]，每个样本四个解释的概率分布
        返回: [B, 2, H] (概率最高的两个解释的向量)
        """
        all_expl_reps = []
        for b in range(len(ref_indices)):
            expl_reps = []
            # 收集所有解释的向量
            for j in range(1, len(ref_indices[b])):
                start = ref_indices[b][j - 1] + 1
                end = ref_indices[b][j]
                if end > start:
                    seg_vec = encoder_output[b][start:end].mean(dim=0)
                else:
                    seg_vec = encoder_output[b][start]
                expl_reps.append(seg_vec)
            # 补齐不足4个解释的情况
            while len(expl_reps) < 4:
                if len(expl_reps)==0:
                    expl_reps.append(torch.zeros_like(encoder_output[0][0]))
                else:
                    expl_reps.append(torch.zeros_like(expl_reps[0]))

            # 只保留4个解释
            expl_reps = expl_reps[:4]

            # 获取当前样本的概率分布并选择top2
            _, top2_indices = torch.topk(prob[b], k=2)
            # 选择对应的解释向量
            top2_expl = [expl_reps[i] for i in top2_indices]

            all_expl_reps.append(torch.stack(top2_expl, dim=0))

        return torch.stack(all_expl_reps, dim=0)  # [B, 2, H]

    def contrastive_loss(self, anchor, positives, labels, temperature=0.07):
        """
        anchor: [B, H] mask位置表示
        positives: [B, 4, H] 四个解释表示
        labels: [B] 正确类别id
        """
        B, H = anchor.shape
        anchor = F.normalize(anchor, dim=1)
        positives = F.normalize(positives, dim=2)

        # logits: [B, 4]
        logits = torch.bmm(anchor.unsqueeze(1), positives.transpose(1, 2)).squeeze(1) / temperature
        loss = F.cross_entropy(logits, labels)
        return loss

    # def explicit_contrastive_loss(self,anchor, positives, labels, temperature=0.07):
    #     anchor = F.normalize(anchor, dim=1)  # [B,H]
    #     positives = F.normalize(positives, dim=2)  # [B,4,H]
    #
    #     # 显式选择正例 [B,H]
    #     positive_samples = positives[torch.arange(len(labels)), labels]
    #
    #     # 显式构建负例 [B,3,H] (同一样本的其他解释)
    #     negative_mask = ~torch.eye(4, dtype=bool)[labels]  # [B,4]
    #     negative_samples = positives[negative_mask].view(len(labels), 3, -1)
    #
    #     # 计算相似度
    #     pos_sim = (anchor * positive_samples).sum(dim=1) / temperature  # [B]
    #     neg_sim = torch.einsum('bh,bnh->bn', anchor, negative_samples) / temperature  # [B,3]
    #
    #     # 组合logits [B, 1+3]
    #     logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
    #
    #     # InfoNCE损失
    #     loss = -pos_sim + torch.log(torch.exp(pos_sim) + torch.exp(neg_sim).sum(dim=1))
    #     return loss.mean()
    def explicit_contrastive_loss(self, anchor, positives, labels, temperature=0.07):
        # 定义样本权重（假设label=2为错误样本）
        weights = torch.where(labels < 2, 2.0, 0.01)  # [B]

        anchor = F.normalize(anchor, dim=1)
        positives = F.normalize(positives, dim=2)
        positive_samples = positives[torch.arange(len(labels)), labels.clamp(max=1)]  # 强制label=0/1
        negative_mask = ~torch.eye(2, dtype=bool)[labels.clamp(max=1)]
        negative_samples = positives[negative_mask].view(len(labels), 1, -1)

        pos_sim = (anchor * positive_samples).sum(dim=1) / temperature
        neg_sim = torch.einsum('bh,bnh->bn', anchor, negative_samples) / temperature
        loss = -pos_sim + torch.log(torch.exp(pos_sim) + torch.exp(neg_sim).sum(dim=1))

        # 加权平均损失
        return (loss * weights).sum() / weights.sum()  # 归一化加权和


    def forward(self, arg, mask_arg, token_mask_indices, ref_indice, Token_id, labels=None):
        # ===== 第一次预测 =====
        encoder_output = self.RoBERTa_MLM.roberta(arg, mask_arg)[0].cuda()
        encoder_output = self.dropout1(encoder_output)
        out_arg = self.RoBERTa_MLM.lm_head(encoder_output)

        out_vocab = torch.zeros(len(arg), self.vocab_size).cuda()
        for i in range(len(arg)):
            out_vocab[i] = out_arg[i][token_mask_indices[i]]

        out_ans1 = out_vocab[:, Token_id]  # [B, 27]
        conn_probs = torch.softmax(out_ans1, dim=1)

        batch_size = conn_probs.size(0)
        rel_probs = torch.zeros(batch_size, 4).cuda()
        rel_probs[:, 0] = conn_probs[:, :4].sum(dim=1)
        rel_probs[:, 1] = conn_probs[:, 4:10].sum(dim=1)
        rel_probs[:, 2] = conn_probs[:, 10:21].sum(dim=1)
        rel_probs[:, 3] = conn_probs[:, 21:].sum(dim=1)

        # ===== Mask低概率段落 =====
        attention1 = mask_segments_by_keyword_bounds(mask_arg, ref_indice, rel_probs)

        # ===== 第二次预测 =====
        encoder_output1 = self.RoBERTa_MLM.roberta(arg, attention1)[0].cuda()
        encoder_output1 = self.dropout2(encoder_output1)
        out_arg = self.RoBERTa_MLM.lm_head(encoder_output1)

        out_vocab = torch.zeros(len(arg), self.vocab_size).cuda()
        for i in range(len(arg)):
            out_vocab[i] = out_arg[i][token_mask_indices[i]]

        out_ans2 = out_vocab[:, Token_id]  # [B, 27]

        # Verbalizer
        pred_word = torch.argmax(out_ans2, dim=1).tolist()
        pred = torch.IntTensor(len(arg), self.num_class).cuda()
        for tid, idx in enumerate(pred_word, 0):
            if idx <= 3:
                pred[tid] = torch.IntTensor([1, 0, 0, 0])
            elif 3 < idx <= 9:
                pred[tid] = torch.IntTensor([0, 1, 0, 0])
            elif 9 < idx <= 20:
                pred[tid] = torch.IntTensor([0, 0, 1, 0])
            elif 20 < idx <= 26:
                pred[tid] = torch.IntTensor([0, 0, 0, 1])

        # ===== 解释增强对比学习 =====
        cl_loss = None
        if labels is not None:
            # 取mask位置的向量
            masked_reps = torch.stack([
                encoder_output1[i][token_mask_indices[i]] for i in range(len(arg))
            ], dim=0)  # [B, H]

            # 取4个解释的向量
            expl_reps = self.get_expl_reps(encoder_output1, ref_indice,rel_probs)  # [B, 2, H]

            # print(rel_probs)
            # print(labels)
            top2_indices = torch.topk(rel_probs, k=2, dim=1, sorted=False).indices
            # print(top2_indices)

            # 创建新标签
            new_labels = torch.full_like(labels, 2)  # 默认值2

            # 检查是否为top2中的第一个位置
            mask_first = (labels == top2_indices[:, 0])
            new_labels[mask_first] = 0

            # 检查是否为top2中的第二个位置
            mask_second = (labels == top2_indices[:, 1])
            new_labels[mask_second] = 1

            # 计算对比损失
            # cl_loss = self.contrastive_loss(masked_reps, expl_reps, labels)
            cl_loss=self.explicit_contrastive_loss(masked_reps,expl_reps,new_labels)

        return pred, out_ans1, out_ans2, cl_loss
