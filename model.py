# coding: UTF-8
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RobertaForMaskedLM, RobertaTokenizer
from prepro_data import interaction_llm
import numpy as np

def normalize(logits):
    return logits-logits.mean()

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
    device = attention_mask.device

    for b in range(B):
        mask = attention_mask[b]
        bounds = bounds_batch[b]
        probs = prob_batch[b]
        N = len(bounds)

        if N < 5:
            continue

        #         if N == 0 or probs.numel() != N:
        #             continue

        # 选出概率最低的若干段索引，降序处理
        rm_idx = torch.topk(probs, k=min(num_to_mask, N), largest=False).indices.tolist()
        # print(probs.tolist())
        # print(rm_idx)
        # print(bounds)
        for k in rm_idx:
            s=bounds[k]
            e=bounds[k+1]-1
            # s, e = bounds[k]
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
        self.dropout1=nn.Dropout(args.dropout)
        self.dropout2=nn.Dropout(0.4)
        # self.dropout3 = nn.Dropout(0.5)
        self.tokenizer = RobertaTokenizer.from_pretrained('roberta-base')

        #输入的ids，输入的attention_mask，mask在输入中的位置，三级连接词对应的ids，转折类中三级连接词数量，因果类中三级连接词数量，扩展类中三级连接词数量，顺承类中三级连接词数量
    def forward(self, arg, mask_arg, token_mask_indices, ref_indice, Token_id,epoch,text_origin):
        # out_arg = self.RoBERTa_MLM(arg, mask_arg)[0].cuda()  # [batch, arg_len, vocab] [16,100,50265]对应的logits
        encoder_output=self.RoBERTa_MLM.roberta(arg,mask_arg)[0].cuda()
        encoder_output=self.dropout1(encoder_output)
        out_arg=self.RoBERTa_MLM.lm_head(encoder_output)


        out_vocab = torch.zeros(len(arg), self.vocab_size).cuda() #[16,50265]
        for i in range(len(arg)):
            out_vocab[i] = out_arg[i][token_mask_indices[i]]  # [arg_len, vocab]
        
        out_ans1 = out_vocab[:, Token_id] # Tensor.cuda()  [12,27]
        # 将27个连接词的概率softmax归一化
        conn_probs = torch.softmax(out_ans1, dim=1)  # [batch_size, 27]

        batch_size = conn_probs.size(0)
        rel_probs = torch.zeros(batch_size, 4).cuda()  # [batch_size, 4]

        # 将连接词概率聚合到关系类别
        rel_probs[:, 0] = conn_probs[:, :4].sum(dim=1)  # 类别0的概率
        rel_probs[:, 1] = conn_probs[:, 4:10].sum(dim=1)  # 类别1的概率
        rel_probs[:, 2] = conn_probs[:, 10:21].sum(dim=1)  # 类别2的概率
        rel_probs[:, 3] = conn_probs[:, 21:].sum(dim=1)  # 类别3的概率

        #排除两个
        mask_arg1=mask_arg.clone()
        attention1=mask_segments_by_keyword_bounds(mask_arg1,ref_indice,rel_probs)

        encoder_output = self.RoBERTa_MLM.roberta(arg, attention1)[0].cuda()
        encoder_output = self.dropout2(encoder_output)
        out_arg = self.RoBERTa_MLM.lm_head(encoder_output)

        out_vocab = torch.zeros(len(arg), self.vocab_size).cuda()  # [16,50265]
        for i in range(len(arg)):
            out_vocab[i] = out_arg[i][token_mask_indices[i]]  # [arg_len, vocab]

        out_ans2 = out_vocab[:, Token_id]  # Tensor.cuda()  [12,27]

        conn_probs2 = torch.softmax(out_ans2, dim=1)
        batch_size = conn_probs.size(0)
        rel_probs2 = torch.zeros(batch_size, 4).cuda()  # [batch_size, 4]

        # 将连接词概率聚合到关系类别
        rel_probs2[:, 0] = conn_probs2[:, :4].sum(dim=1)  # 类别0的概率
        rel_probs2[:, 1] = conn_probs2[:, 4:10].sum(dim=1)  # 类别1的概率
        rel_probs2[:, 2] = conn_probs2[:, 10:21].sum(dim=1)  # 类别2的概率
        rel_probs2[:, 3] = conn_probs2[:, 21:].sum(dim=1)  # 类别3的概率

        logits_rule = torch.zeros(batch_size, 27).cuda()
        if epoch>=0:
        #自我反思后大模型额外针对两种易混淆的类别生成判定规则
            arg_rule,attention_rule,process_mask,mask_indice_new=interaction_llm(arg,attention1,rel_probs2,self.tokenizer,text_origin,ref_indice,epoch)
            # 初始化全零logits
            # 只对需要处理的样本进行预测
            if torch.any(torch.tensor(process_mask).cuda()):
                # 提取需要处理的样本
                mask_tensor = torch.tensor(process_mask).cuda()
                arg_to_process = arg_rule[mask_tensor]
                attention_to_process = attention_rule[mask_tensor]
                # mask_indice_new_to_process=mask_indice_new[mask_tensor]
                mask_indice_new_np=np.array(mask_indice_new)
                mask_tensor_np=mask_tensor.cpu().numpy()
                mask_indice_new_to_process=mask_indice_new_np[mask_tensor_np].tolist()


                if len(arg_to_process) > 0:
                    encoder_output_last = self.RoBERTa_MLM.roberta(arg_to_process.long(), attention_to_process.long())[
                        0].cuda()
                    encoder_output_last = self.dropout2(encoder_output_last)
                    out_arg_new = self.RoBERTa_MLM.lm_head(encoder_output_last)

                    out_vocab = torch.zeros(len(arg_to_process), self.vocab_size).cuda()  # [16,50265]
                    for i in range(len(arg_to_process)):
                        out_vocab[i] = out_arg_new[i][mask_indice_new_to_process[i]]  # [arg_len, vocab]

                    out_ans_new = out_vocab[:, Token_id]  # Tensor.cuda()  [12,27]
                    # encoder_output_last = self.dropout3(encoder_output_last)
                    # processed_logits = self.f1(encoder_output_last)
                    # cls_logits = processed_logits.mean(dim=1)

                    # 将结果放回对应位置
                    logits_rule[mask_tensor] = out_ans_new
        p2 = torch.softmax(out_ans2,dim=1)
        entropy = -torch.sum(p2 * torch.log(p2 + 1e-8), dim=1)
        alpha = torch.sigmoid(entropy - 1.5).unsqueeze(1)
        out_ans_last = out_ans2 + alpha * normalize(logits_rule)
        #out_ans_last=out_ans2+0.5*logits_rule


        # Verbalizer
        pred_word = torch.argmax(out_ans_last, dim=1).tolist() # list  12
        pred = torch.IntTensor(len(arg), self.num_class).cuda() #[12,4]
        for tid, idx in enumerate(pred_word, 0):
            if idx <=3:
                pred[tid] = torch.IntTensor([1, 0, 0, 0])
            elif 3<idx<=9 :
                pred[tid] = torch.IntTensor([0, 1, 0, 0])
            elif 9<idx<=20:
                pred[tid] = torch.IntTensor([0, 0, 1, 0])
            elif 20<idx<=26:
                pred[tid] = torch.IntTensor([0, 0, 0, 1])

        # return pred, out_ans1, out_ans2

        return pred, out_ans1, out_ans2, logits_rule, process_mask,out_ans_last
