# -*- coding: utf-8 -*-
"""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
"""

import time
import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable
from sklearn.metrics import f1_score
from load_data import load_data
from prepro_data import prepro_data_train, prepro_data_dev, prepro_data_test,delete_exp_by_keyword_bounds,interaction_llm
from transformers import RobertaTokenizer, AdamW, get_linear_schedule_with_warmup
from parameter import parse_args
from tqdm import tqdm
from torch.optim.lr_scheduler import ReduceLROnPlateau
import pandas as pd
from model import RoBERTa_MLM,mask_segments_by_keyword_bounds
import random
import time

torch.cuda.empty_cache()
args = parse_args()  # load parameters


# set seed for random number
def setup_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

# random_seed=random.randint(0,50000)
# print(random_seed)
setup_seed(2964)

# load RoBERTa model
model_name = 'roberta-base'
tokenizer = RobertaTokenizer.from_pretrained(model_name)

# load data tsv file
train_data, dev_data, test_data = load_data()

# get arg_1 arg_2 label from data
train_arg_1, train_arg_2, train_label,train_label_conn,train_comparison,train_contingency,train_expansion,train_temporal = prepro_data_train(train_data)
dev_arg_1, dev_arg_2, dev_label,dev_label_conn,dev_comparison,dev_contingency,dev_expansion,dev_temporal = prepro_data_dev(dev_data)
test_arg_1, test_arg_2, test_label,test_label_conn,test_comparison,test_contingency,test_expansion,test_temporal = prepro_data_test(test_data)

label_conn=torch.LongTensor(train_label_conn)
label_tr = torch.LongTensor(train_label)
label_de = torch.LongTensor(dev_label)
label_te = torch.LongTensor(test_label)
print('Data loaded')

ans_word={'although':0,'nevertheless':1,'but':2,'however':3,
          'because':4,'as':5,'so':6,'consequently':7,'thus':8,'since':9,
          'instead':10,'rather':11,'or':12,'and':13,'also':14,'furthermore':15,'instance':16,'example':17,'first':18,'indeed':19,'specifically':20,
          'then':21,'subsequently':22,'previously':23,'earlier':24,'after':25,'meanwhile':26}

Token_id=[1712,21507,53,959,
           142,25,98,28766,4634,187,
           1386,1195,50,8,67,43681,4327,1246,78,5329,4010,
           172,8960,1433,656,71,6637]


def get_batch(text_data1, text_data2,comparison,contingency,expansion,temporal, indices):
    indices_ids = []
    indices_mask = []
    mask_indices = []  # the place of '<mask>' in 'input_ids'
    ref_indices=[]
    text=[]
#'Arg:'+text_data1[idx]+'Arg2:'+text_data2[idx]+'</s></s>The relationship between Arg1 and Arg2 is'+'<mask>'
    for idx in indices:
        encode_dict = tokenizer.encode_plus(
            'Arg1:' + text_data1[idx] + ' ' + 'Arg2:' + text_data2[idx] +
            'The conjunction between Arg1 and Arg2 is <mask> ,so which of the following options represents the relationship between Arg1 and Arg2 ? A. Comparison B. Contingency C. Expansion D. Temporal' + 'Reference explanation: </s> 1.' +
            comparison[idx] + ' </s> 2.' + contingency[idx] + ' </s> 3.' + expansion[idx] + ' </s> 4.' + temporal[idx],
            # Prompt 2
            # text_data1[idx] + ' <mask> ' + text_data2[idx],                 # Prompt 1
            add_special_tokens=True,
            padding='max_length',
            max_length=args.len_arg,
            truncation=True,
            pad_to_max_length=True,
            return_attention_mask=True,
            return_tensors='pt')
        indices_ids.append(encode_dict['input_ids'])
        indices_mask.append(encode_dict['attention_mask'])
        try: mask_indices.append(np.argwhere(np.array(encode_dict['input_ids']) == 50264)[0][1])  # id of <mask> is 50264
        except IndexError:
            print(encode_dict['input_ids'])
            print(np.argwhere(np.array(encode_dict['input_ids']) == 50264))
            print(text_data1[idx])

        try: ref_indices.append(np.where(np.array(encode_dict['input_ids']) == 2)[1])  # id of <mask> is 50264
        except IndexError:
            print(encode_dict['input_ids'])
            print(np.argwhere(np.array(encode_dict['input_ids']) == 2))
        text.append(text_data1[idx] + '||' + text_data2[idx] + '||' + comparison[idx] + '||' + contingency[idx] + '||' +
                    expansion[idx] + '||' + temporal[idx])

    batch_ids = torch.cat(indices_ids, dim=0)
    batch_mask = torch.cat(indices_mask, dim=0)

    return batch_ids, batch_mask, mask_indices, ref_indices, text


# ---------- network ----------
net = RoBERTa_MLM(args).cuda()

# AdamW
no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
optimizer_grouped_parameters = [
    {'params': [p for n, p in net.named_parameters() if not any(nd in n for nd in no_decay)], 'weight_decay': args.wd},
    {'params': [p for n, p in net.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
]
optimizer = AdamW(params=optimizer_grouped_parameters, lr=args.lr,weight_decay=args.wd)
lr_scheduler = get_linear_schedule_with_warmup(optimizer=optimizer,
                                                num_warmup_steps=args.lr_warmup_steps,
                                                num_training_steps=len(train_data) * args.num_epoch)
# lr_scheduler=ReduceLROnPlateau(optimizer=optimizer,mode='max',factor=0.5,patience=1)

criterion = nn.CrossEntropyLoss().cuda()

# creat file to save model and result
file_out = open('./' + args.file_out + '.txt', "w")
f_weight=open('label_weight_second.txt','w',encoding='utf-8')

print('epoch_num:', args.num_epoch)
print('epoch_num:', args.num_epoch, file=file_out)
print('wd:', args.wd)
print('wd:', args.wd, file=file_out)
print('initial_lr:', args.lr)
print('initial_lr:', args.lr, file=file_out)
#
best_f1=0
# ##################################  epoch  #################################
for epoch in range(args.num_epoch):
    print('Epoch: ', epoch + 1)
    print('Epoch: ', epoch + 1, file=file_out)
    # all_indices = torch.randperm(args.train_size).split(args.batch_size)
    loss_epoch = 0.0
    acc = 0.0
    f1_pred = torch.IntTensor([]).cuda()
    f1_truth = torch.IntTensor([]).cuda()
    start = time.time()

    print('lr:', optimizer.state_dict()['param_groups'][0]['lr'])
    print('lr:', optimizer.state_dict()['param_groups'][0]['lr'], file=file_out)

    ############################################################################
    ##################################  train  #################################
    ############################################################################
    net.train()
    all_indices = torch.randperm(args.train_size).split(args.batch_size)
    for i, batch_indices in enumerate(tqdm(all_indices,desc='Training Batch'), 1):
        # get a batch of wordvecs
        batch_arg, mask_arg, token_mask_indices, ref_indices,text_origin = get_batch(train_arg_1, train_arg_2,train_comparison,train_contingency,train_expansion,train_temporal, batch_indices)

        batch_arg = batch_arg.cuda()

        mask_arg = mask_arg.cuda()

        y = Variable(label_tr[batch_indices]).cuda()
        y_conn=label_conn[batch_indices].cuda() #[12] 三级标签实际

        # fed data into network
        #out_sense[12,4]一级标签的独热编码  out_ans[12,27] 三级标签的logits
        out_sense, out_ans1, out_ans2,logits_rule,mask_tensor,out_ans_last = net(batch_arg, mask_arg, token_mask_indices,ref_indices, Token_id,epoch,text_origin)
        #输入的ids，输入的attention_mask，mask在输入中的位置，三级连接词对应的ids，转折类中三级连接词数量，因果类中三级连接词数量，扩展类中三级连接词数量，顺承类中三级连接词数量
        _, pred_ans = torch.max(out_ans2, dim=1) #[12] 三级标签预测

        _, pred = torch.max(out_sense, dim=1) #【12】 一级标签预测
        _, truth = torch.max(y, dim=1) #[12] 一级标签实际

        num_correct = (pred == truth).sum()
        acc += num_correct.item()
        f1_pred = torch.cat((f1_pred, pred), 0)
        f1_truth = torch.cat((f1_truth, truth), 0)

        # loss
        loss1 = criterion(out_ans2, y_conn)
        loss2 = criterion(out_ans1, y_conn)
        if len(y_conn[mask_tensor])==0:
            loss3=0
        else:
            loss3 = criterion(logits_rule[mask_tensor], y_conn[mask_tensor])
        loss4=criterion(out_ans_last,y_conn)
        # print(logits_rule[mask_tensor])
        # print(y_conn[mask_tensor])
        loss=loss1+loss2+loss3+2*loss4


        # optimize
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        lr_scheduler.step()



        # report
        loss_epoch += loss.item()
        if i % (3000 // args.batch_size) == 0:
            print('loss={:.4f}, acc={:.4f}, F1_score={:.4f}'.format(loss_epoch / (3000 // args.batch_size), acc / 3000,
                                                                    f1_score(f1_truth.cpu(), f1_pred.cpu(),
                                                                              average='macro')), file=file_out)
            print('loss={:.4f}, acc={:.4f}, F1_score={:.4f}'.format(loss_epoch / (3000 // args.batch_size), acc / 3000,
                                                                    f1_score(f1_truth.cpu(), f1_pred.cpu(),
                                                                              average='macro')))
            loss_epoch = 0.0
            acc = 0.0
            f1_pred = torch.IntTensor([]).cuda()
            f1_truth = torch.IntTensor([]).cuda()
    end = time.time()
    print('Training Time: {:.2f}s'.format(end - start))

    ############################################################################
    ##################################  dev  ###################################
    ############################################################################
    all_indices = torch.randperm(args.dev_size).split(args.batch_size)
    loss_epoch = []
    acc = 0.0
    f1_pred = torch.IntTensor([]).cuda()
    f1_truth = torch.IntTensor([]).cuda()

    net.eval()
    for batch_indices in all_indices:
        # get a batch of wordvecs
        batch_arg, mask_arg, token_mask_indices, ref_indices,text_origin = get_batch(dev_arg_1, dev_arg_2,dev_comparison,dev_contingency,dev_expansion,dev_temporal, batch_indices)

        batch_arg = batch_arg.cuda()

        mask_arg = mask_arg.cuda()

        y = Variable(label_de[batch_indices]).cuda()

        # fed data into network
        out_sense, out_ans1, out_ans2,logits_rule,mask_tensor,out_ans_last= net(batch_arg, mask_arg, token_mask_indices,ref_indices, Token_id,epoch,text_origin)
        _, pred = torch.max(out_sense, dim=1)
        _, truth = torch.max(y, dim=1)
        num_correct = (pred == truth).sum()
        acc += num_correct.item()
        f1_pred = torch.cat((f1_pred, pred), 0)
        f1_truth = torch.cat((f1_truth, truth), 0)

    dev_acc=acc / args.dev_size
    dev_f1=f1_score(f1_truth.cpu(), f1_pred.cpu(),average='macro')
    # lr_scheduler.step(dev_f1)
    if dev_f1>best_f1:
        best_f1=dev_f1
        torch.save(net.state_dict(), './weights/best_model8.pth')

    # report
    print('Dev Acc={:.4f}, Dev F1_score={:.4f}'.format(acc / args.dev_size, f1_score(f1_truth.cpu(), f1_pred.cpu(),
                                                                                     average='macro')), file=file_out)
    print('Dev Acc={:.4f}, Dev F1_score={:.4f}'.format(acc / args.dev_size,  f1_score(f1_truth.cpu(), f1_pred.cpu(),
                                                                                      average='macro')))

    ############################################################################
    ##################################  test  ##################################
    ############################################################################
# f2=open('threshhold_test/test0.75_3.txt','a',encoding='utf-8')
net = RoBERTa_MLM(args).cuda()
net.load_state_dict(torch.load('weights/best_model6.pth'))
all_indices = torch.arange(args.test_size).split(args.batch_size)
loss_epoch = []
acc = 0.0
f1_pred = torch.IntTensor([]).cuda()
f1_truth = torch.IntTensor([]).cuda()
net.eval()

result=[]
dict_answer={0:'Comparison',1:'Contingency',2:'Expansion',3:'Temporal'}
# Just for Multi-Prompt case
'''
test_pred = torch.zeros(1474, 4)
test_truth = torch.zeros(1474, 4)
'''
start=time.time()
def normalize(logits):
    return logits-logits.mean()

for batch_indices in all_indices:
    # get a batch of wordvecs
    batch_arg, mask_arg, token_mask_indices ,ref_indices,text_origin= get_batch(test_arg_1, test_arg_2, test_comparison,test_contingency,test_expansion,test_temporal,batch_indices)

    batch_arg = batch_arg.cuda()
    mask_arg = mask_arg.cuda()
    y = Variable(label_te[batch_indices]).cuda()

    # batch_arg,mask_arg=delete_exp_by_keyword_bounds(batch_arg,mask_arg,y,ref_indices)

    encoder_output=net.RoBERTa_MLM.roberta(batch_arg, mask_arg)[0].cuda()
    out_arg=net.RoBERTa_MLM.lm_head(encoder_output)
    # encoder_output = self.RoBERTa_MLM.roberta(arg, mask_arg)[0].cuda()
    # out_arg = self.RoBERTa_MLM.lm_head(encoder_output)
    #
    out_vocab = torch.zeros(len(batch_arg), 50265).cuda()  # [16,50265]
    for i in range(len(batch_arg)):
        out_vocab[i] = out_arg[i][token_mask_indices[i]]  # [arg_len, vocab]

    out_ans = out_vocab[:, Token_id]  # Tensor.cuda()  [12,27]

    # 将27个连接词的概率softmax归一化
    conn_probs = torch.softmax(out_ans, dim=1)  # [batch_size, 27]


    batch_size = conn_probs.size(0)
    rel_probs = torch.zeros(batch_size, 4).cuda()  # [batch_size, 4]

    # 将连接词概率聚合到关系类别
    rel_probs[:, 0] = conn_probs[:, :4].sum(dim=1)  # 类别0的概率
    rel_probs[:, 1] = conn_probs[:, 4:10].sum(dim=1)  # 类别1的概率
    rel_probs[:, 2] = conn_probs[:, 10:21].sum(dim=1)  # 类别2的概率
    rel_probs[:, 3] = conn_probs[:, 21:].sum(dim=1)  # 类别3的概率

    rm_idx = torch.topk(rel_probs, k=2, largest=True).indices.tolist()

    # 排除两个
    mask_arg1=mask_arg.clone()
    attention1 = mask_segments_by_keyword_bounds(mask_arg1, ref_indices, rel_probs)

    # print(mask_arg)
    # print(attention1)

    encoder_output = net.RoBERTa_MLM.roberta(batch_arg, attention1)[0].cuda()
    out_arg = net.RoBERTa_MLM.lm_head(encoder_output)

    out_vocab = torch.zeros(len(batch_arg), 50265).cuda()  # [16,50265]
    for i in range(len(batch_arg)):
        out_vocab[i] = out_arg[i][token_mask_indices[i]]  # [arg_len, vocab]

    out_ans = out_vocab[:, Token_id]  # Tensor.cuda()  [12,27]

    conn_probs2 = torch.softmax(out_ans, dim=1)  # [batch_size, 27]


    batch_size = conn_probs2.size(0)
    rel_probs2 = torch.zeros(batch_size, 4).cuda()  # [batch_size, 4]

    # 将连接词概率聚合到关系类别
    rel_probs2[:, 0] = conn_probs2[:, :4].sum(dim=1)  # 类别0的概率
    rel_probs2[:, 1] = conn_probs2[:, 4:10].sum(dim=1)  # 类别1的概率
    rel_probs2[:, 2] = conn_probs2[:, 10:21].sum(dim=1)  # 类别2的概率
    rel_probs2[:, 3] = conn_probs2[:, 21:].sum(dim=1)  # 类别3的概率


    rm_idx2 = torch.topk(rel_probs2, k=2, largest=True).indices.tolist()

    # 自我反思后大模型额外针对两种易混淆的类别生成判定规则
    logits_rule = torch.zeros(batch_size, 27).cuda()
    arg_rule, attention_rule, process_mask,mask_indice_new = interaction_llm(batch_arg, attention1, rel_probs2, conn_probs2, tokenizer, text_origin,
                                                             ref_indices, 6,rel_probs,conn_probs,batch_indices)
    # # 初始化全零logits
    # # 只对需要处理的样本进行预测
    if torch.any(torch.tensor(process_mask).cuda()):
        # 提取需要处理的样本
        mask_tensor = torch.tensor(process_mask).cuda()
        arg_to_process = arg_rule[mask_tensor]
        attention_to_process = attention_rule[mask_tensor]
        # mask_indice_new_to_process=mask_indice_new[mask_tensor]
        mask_indice_new_np = np.array(mask_indice_new)
        mask_tensor_np = mask_tensor.cpu().numpy()
        mask_indice_new_to_process = mask_indice_new_np[mask_tensor_np].tolist()

        if len(arg_to_process) > 0:
            encoder_output_last = net.RoBERTa_MLM.roberta(arg_to_process.long(), attention_to_process.long())[
                0].cuda()
            out_arg_new = net.RoBERTa_MLM.lm_head(encoder_output_last)

            out_vocab = torch.zeros(len(arg_to_process), 50265).cuda()  # [16,50265]
            for i in range(len(arg_to_process)):
                out_vocab[i] = out_arg_new[i][mask_indice_new_to_process[i]]  # [arg_len, vocab]

            out_ans_new = out_vocab[:, Token_id]  # Tensor.cuda()  [12,27]
            # 将结果放回对应位置
            logits_rule[mask_tensor] = out_ans_new

    # input_embeds = net.RoBERTa_MLM.roberta.embeddings.word_embeddings(batch_arg)
    # print(ref_indices)
    # attribute_label_prediction(net, input_embeds, attention1, token_mask_indices, Token_id, tokenizer, batch_arg,
    #                            f_weight, ref_indices)
    #
    p2=torch.softmax(out_ans,dim=1)
    entropy=-torch.sum(p2*torch.log(p2+1e-8),dim=1)
    alpha=torch.sigmoid(entropy-1.5).unsqueeze(1)
    out_ans_last=out_ans+alpha*normalize(logits_rule)
    # f.write(str(out_ans))
    # f.write(str(logits_rule))
    label=[]
    # # Verbalizer
    pred_word = torch.argmax(out_ans_last, dim=1).tolist()  # list  12
    pred = torch.IntTensor(len(batch_arg), 4).cuda()  # [12,4]
    for tid, idx in enumerate(pred_word, 0):
        if idx <= 3:
            pred[tid] = torch.IntTensor([1, 0, 0, 0])
            label.append('Comparison')
        elif 3 < idx <= 9:
            pred[tid] = torch.IntTensor([0, 1, 0, 0])
            label.append('Contingency')
        elif 9 < idx <= 20:
            pred[tid] = torch.IntTensor([0, 0, 1, 0])
            label.append('Expansion')
        elif 20 < idx <= 26:
            pred[tid] = torch.IntTensor([0, 0, 0, 1])
            label.append('Temporal')

    out_sense=pred
    _, truth = torch.max(y, dim=1)

    ot = torch.softmax(out_ans_last, dim=1)
    # for i in range(len(batch_indices)):
    #     t = ot[i].detach().cpu()
    #     f2.write(str(batch_indices[i]) + '||' + str(["{:.4f}".format(x) for x in t.tolist()]) + str(label[i])+'\n')

    # print(truth)
    # 收集结果
    # for i in range(len(batch_arg)):
    #     ls1 = []
    #     ls2 = []
    #     ls1.append(format(rel_probs[i][0].item(),'.6f'))
    #     ls1.append(format(rel_probs[i][1].item(), '.6f'))
    #     ls1.append(format(rel_probs[i][2].item(), '.6f'))
    #     ls1.append(format(rel_probs[i][3].item(), '.6f'))
    #     ls2.append(format(rel_probs2[i][0].item(), '.6f'))
    #     ls2.append(format(rel_probs2[i][1].item(), '.6f'))
    #     ls2.append(format(rel_probs2[i][2].item(), '.6f'))
    #     ls2.append(format(rel_probs2[i][3].item(), '.6f'))
    #     result.append({
    #         "prob1":ls1,
    #         "prob2":ls2,
    #         "pred": label[i],
    #         "True_Label": dict_answer[truth[i].item()],
    #         "Arg1": test_arg_1[batch_indices[i]],
    #         "Arg2": test_arg_2[batch_indices[i]],
    #         # "First1": dict_answer[rm_idx[i][0]],
    #         # "First2": dict_answer[rm_idx[i][1]],
    #         # "Second": label[i],
    #         # "True_Label": dict_answer[truth[i].item()],
    #         # "prob1":format(rel_probs2[i][rm_idx2[i][0]].item(),'.4f'),
    #         # "prob2": format(rel_probs2[i][rm_idx2[i][1]].item(),'.4f'),
    #         # "Arg1": test_arg_1[batch_indices[i]],
    #         # "Arg2": test_arg_2[batch_indices[i]],
    #         "Comparison_Explanation": test_comparison[batch_indices[i]],
    #         "Contingency_Explanation": test_contingency[batch_indices[i]],
    #         "Expansion_Explanation": test_expansion[batch_indices[i]],
    #         "Temporal_Explanation": test_temporal[batch_indices[i]],
    #     })
    # # 保存到CSV文件
    # df = pd.DataFrame(result)
    # df.to_csv("prediction_results1.csv", index=False, encoding='utf-8')
    # fed data into network
    # out_sense, out_ans = net(batch_arg, mask_arg, token_mask_indices, Token_id)

    # Just for Multi-Prompt case
    # choose the appropriate Prompt(1 2 3) and other parameters
    # save outputs of the model
    # all test_truth are the same
    '''
    # -------------------------
    for i in range(len(batch_indices)):
        test_pred[batch_indices[i]] = out_sense[i]
        test_truth[batch_indices[i]] = y[i]
    if epoch == 5:                        # epoch(variable) + 1 = epoch(real)
        torch.save(test_pred, './RoBERTa_prompt1.pth')
        # torch.save(test_truth, './test_truth.pth')   # once is ok
    # ------------------------
    '''

    _, pred = torch.max(out_sense, dim=1)
    _, truth = torch.max(y, dim=1)
    num_correct = (pred == truth).sum()
    acc += num_correct.item()
    f1_pred = torch.cat((f1_pred, pred), 0)
    f1_truth = torch.cat((f1_truth, truth), 0)
#
#     # report
end=time.time()
print(f"time:{end-start:4f} seconds")
print('Test Acc={:.4f}, Test F1_score={:.4f}'.format(acc / args.test_size, f1_score(f1_truth.cpu(), f1_pred.cpu(),
                                                                                    average='macro')), file=file_out)
print('Test Acc={:.4f}, Test F1_score={:.4f}'.format(acc / args.test_size, f1_score(f1_truth.cpu(), f1_pred.cpu(),
                                                                                    average='macro')))
print(f1_score(f1_truth.cpu(),f1_pred.cpu(),average=None))

file_out.close()
