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
from prepro_data import prepro_data_train, prepro_data_dev, prepro_data_test
from transformers import RobertaTokenizer, AdamW, get_linear_schedule_with_warmup
from parameter import parse_args
from tqdm import tqdm

from model import RoBERTa_MLM, mask_segments_by_keyword_bounds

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


setup_seed(args.seed)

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
    # max_text_length=300
#'Arg:'+text_data1[idx]+'Arg2:'+text_data2[idx]+'</s></s>The relationship between Arg1 and Arg2 is'+'<mask>'
    for idx in indices:
        # text1=text_data1[idx][:max_text_length]
        # text2=text_data2[idx][:max_text_length]
        encode_dict = tokenizer.encode_plus(
            'Arg1:' + text_data1[idx] + ' ' + 'Arg2:' + text_data2[idx] +
            'The conjunction between Arg1 and Arg2 is <mask> ,so which of the following options represents the relationship betwween Arg1 and Arg2 ? A. Comparison B. Contingency C. Expansion D. Temporal' + 'Reference explanation: </s> 1.' +
            comparison[idx] + ' </s> 2.' + contingency[idx] + ' </s> 3.' + expansion[idx] + ' </s> 4.' + temporal[idx],
            # 'Arg1:' + text1 + ' ' + 'Arg2:' + text2 +
            # 'The conjunction between Arg1 and Arg2 is <mask> ,so which of the following options represents the relationship between Arg1 and Arg2 ? A. Comparison B. Contingency C. Expansion D. Temporal' + 'Reference explanation: </s> 1.' +
            # comparison[idx] + ' </s> 2.' + contingency[idx] + ' </s> 3.' + expansion[idx] + ' </s> 4.' + temporal[idx],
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

        try: ref_indices.append(np.where(np.array(encode_dict['input_ids']) == 2)[1])  # id of <mask> is 50264
        except IndexError:
            print(encode_dict['input_ids'])
            print(np.argwhere(np.array(encode_dict['input_ids']) == 2))

    batch_ids = torch.cat(indices_ids, dim=0)
    batch_mask = torch.cat(indices_mask, dim=0)

    # return batch_ids, batch_mask, mask_indices
    return batch_ids, batch_mask, mask_indices, ref_indices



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

criterion = nn.CrossEntropyLoss().cuda()

# creat file to save model and result
file_out = open('./' + args.file_out + '.txt', "w")

print('epoch_num:', args.num_epoch)
print('epoch_num:', args.num_epoch, file=file_out)
print('wd:', args.wd)
print('wd:', args.wd, file=file_out)
print('initial_lr:', args.lr)
print('initial_lr:', args.lr, file=file_out)

best_f1=0
##################################  epoch  #################################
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
        batch_arg, mask_arg, token_mask_indices, ref_indices = get_batch(train_arg_1, train_arg_2,train_comparison,train_contingency,train_expansion,train_temporal, batch_indices)

        batch_arg = batch_arg.cuda()

        mask_arg = mask_arg.cuda()

        y = Variable(label_tr[batch_indices]).cuda()
        y_conn=label_conn[batch_indices].cuda() #[12] 三级标签实际

        # fed data into network
        #out_sense[12,4]一级标签的独热编码  out_ans[12,27] 三级标签的logits
        out_sense, out_ans1, out_ans2 = net(batch_arg, mask_arg, token_mask_indices,ref_indices,  Token_id)
        #输入的ids，输入的attention_mask，mask在输入中的位置，三级连接词对应的ids，转折类中三级连接词数量，因果类中三级连接词数量，扩展类中三级连接词数量，顺承类中三级连接词数量
        _, pred_ans = torch.max(out_ans2, dim=1) #[12] 三级标签预测

        _, pred = torch.max(out_sense, dim=1) #【12】 一级标签预测
        _, truth = torch.max(y, dim=1) #[12] 一级标签实际

        num_correct = (pred == truth).sum()
        acc += num_correct.item()
        f1_pred = torch.cat((f1_pred, pred), 0)
        f1_truth = torch.cat((f1_truth, truth), 0)

        # loss
        loss1 = criterion(out_ans1, y_conn)
        loss2 = criterion(out_ans2, y_conn)
        loss=loss1+loss2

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
        batch_arg, mask_arg, token_mask_indices, ref_indices = get_batch(dev_arg_1, dev_arg_2,dev_comparison,dev_contingency,dev_expansion,dev_temporal, batch_indices)

        batch_arg = batch_arg.cuda()

        mask_arg = mask_arg.cuda()

        y = Variable(label_de[batch_indices]).cuda()

        # fed data into network
        out_sense, out_ans1, out_ans2 = net(batch_arg, mask_arg, token_mask_indices, ref_indices, Token_id)
        _, pred = torch.max(out_sense, dim=1)
        _, truth = torch.max(y, dim=1)
        num_correct = (pred == truth).sum()
        acc += num_correct.item()
        f1_pred = torch.cat((f1_pred, pred), 0)
        f1_truth = torch.cat((f1_truth, truth), 0)
    dev_acc=acc / args.dev_size
    dev_f1=f1_score(f1_truth.cpu(), f1_pred.cpu(),average='macro')
    if dev_f1>best_f1:
        best_f1=dev_f1
        torch.save(net.state_dict(), './weights/best_model.pth')

    # report
    print('Dev Acc={:.4f}, Dev F1_score={:.4f}'.format(acc / args.dev_size, f1_score(f1_truth.cpu(), f1_pred.cpu(),
                                                                                     average='macro')), file=file_out)
    print('Dev Acc={:.4f}, Dev F1_score={:.4f}'.format(acc / args.dev_size,  f1_score(f1_truth.cpu(), f1_pred.cpu(),
                                                                                      average='macro')))

    ############################################################################
    ##################################  test  ##################################
    ############################################################################
net = RoBERTa_MLM(args).cuda()
net.load_state_dict(torch.load('weights/best_model.pth'))
all_indices = torch.randperm(args.test_size).split(args.batch_size)
loss_epoch = []
acc = 0.0
f1_pred = torch.IntTensor([]).cuda()
f1_truth = torch.IntTensor([]).cuda()
net.eval()

# Just for Multi-Prompt case
'''
test_pred = torch.zeros(1474, 4)
test_truth = torch.zeros(1474, 4)
'''

for batch_indices in all_indices:
    # get a batch of wordvecs
    batch_arg, mask_arg, token_mask_indices, ref_indices = get_batch(test_arg_1, test_arg_2, test_comparison,test_contingency,test_expansion,test_temporal,batch_indices)

    batch_arg = batch_arg.cuda()

    mask_arg = mask_arg.cuda()

    y = Variable(label_te[batch_indices]).cuda()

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

    attention1 = mask_segments_by_keyword_bounds(mask_arg, ref_indices, rel_probs)

    encoder_output = net.RoBERTa_MLM.roberta(batch_arg, attention1)[0].cuda()
    out_arg = net.RoBERTa_MLM.lm_head(encoder_output)

    out_vocab = torch.zeros(len(batch_arg), 50265).cuda()  # [16,50265]
    for i in range(len(batch_arg)):
        out_vocab[i] = out_arg[i][token_mask_indices[i]]  # [arg_len, vocab]

    out_ans = out_vocab[:, Token_id]  # Tensor.cuda()  [12,27]

    # conn_probs2 = torch.softmax(out_ans, dim=1)  # [batch_size, 27]
    #
    # batch_size = conn_probs2.size(0)
    # rel_probs2 = torch.zeros(batch_size, 4).cuda()  # [batch_size, 4]
    #
    # # 将连接词概率聚合到关系类别
    # rel_probs2[:, 0] = conn_probs[:, :4].sum(dim=1)  # 类别0的概率
    # rel_probs2[:, 1] = conn_probs[:, 4:10].sum(dim=1)  # 类别1的概率
    # rel_probs2[:, 2] = conn_probs[:, 10:21].sum(dim=1)  # 类别2的概率
    # rel_probs2[:, 3] = conn_probs[:, 21:].sum(dim=1)  # 类别3的概率

    # rm_idx2 = torch.topk(rel_probs,
    #
    # # Verbalizer
    pred_word = torch.argmax(out_ans, dim=1).tolist()  # list  12
    pred = torch.IntTensor(len(batch_arg), 4).cuda()  # [12,4]
    for tid, idx in enumerate(pred_word, 0):
        if idx <= 3:
            pred[tid] = torch.IntTensor([1, 0, 0, 0])
        elif 3 < idx <= 9:
            pred[tid] = torch.IntTensor([0, 1, 0, 0])
        elif 9 < idx <= 20:
            pred[tid] = torch.IntTensor([0, 0, 1, 0])
        elif 20 < idx <= 26:
            pred[tid] = torch.IntTensor([0, 0, 0, 1])
    out_sense=pred
        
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

    # report
print('Test Acc={:.4f}, Test F1_score={:.4f}'.format(acc / args.test_size, f1_score(f1_truth.cpu(), f1_pred.cpu(),
                                                                                    average='macro')), file=file_out)
print('Test Acc={:.4f}, Test F1_score={:.4f}'.format(acc / args.test_size, f1_score(f1_truth.cpu(), f1_pred.cpu(),
                                                                                    average='macro')))
print(f1_score(f1_truth.cpu(),f1_pred.cpu(),average=None))

file_out.close()
