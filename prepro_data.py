# -*- coding: utf-8 -*-

import re
import torch
from captum.attr import IntegratedGradients
import dashscope
from string import Template
import numpy as np

"""
conn_label = ['by being', 'on the one hand', 'in response', 'particularly', 'on the whole', 'as of now', 'while', 'although', 'while being', 'still',
               'next', 'specifically', 'if we are', 'if one is to', 'thereby', 'ultimately', 'as a consequence', 'because it was', 'nonetheless', 'with',
               'with the purpose of', 'for one thing', 'despite this', 'accordingly', 'if she is', 'all the while', 'namely', 'eventually', 'more specifically', 'given',
               'separately', 'in the end', 'granted', 'and', 'as a result of being', 'to this end', 'in general', 'though', 'consequently', 'in summary',
               'likewise', 'in sum', 'if one were', 'whereas', 'when', 'it is because', 'with the goal', 'if I am', 'at the time', 'in order to',
               'because of being', 'in being', 'were one to', 'during that time', 'in order for them', 'if you are', 'thus being', 'insofar as', 'now', 'through',
               'for the reason that', 'for that purpose', 'as', 'for example', 'by means of', 'on account of being', 'in comparison', 'further', 'since then', 'thus',
               'since', 'simultaneously', 'furthermore', 'as a result of having', 'conversely', 'on the other hand', 'instead', 'in particular', 'in comparison to the fact', 'as part of that',
               'if one is', 'alternatively', 'besides', 'after', 'soon', 'considering that', 'at the same time', 'nevertheless', "what's more", 'in other words',
               'also', 'first', 'additionally', 'before', 'that is', 'as it turns out', 'but', 'in short', 'even though', 'similarly',
               'with the goal of', 'as a result of', 'in addition', 'in', 'after being', 'in the meantime', 'rather', 'yet', 'thereafter', 'in this case',
               'if we were', 'before that', 'for instance', 'upon', 'inasmuch as', 'however', 'afterwards', 'despite', 'in contrast', 'by contrast',
               'This is because', 'later', 'if it was', 'in addition to being', 'overall', 'given that', 'for', 'therefore', 'after all', 'so that',
               'despite being', 'previously', 'in order to be', 'then', 'otherwise', 'finally', 'or', 'indeed', 'in fact', 'prior to this',
               'if they were', 'more to the point', 'if they are', 'in addition to', 'for the purpose of', 'in order', 'plus', 'moreover', 'as such', 'by comparison',
               'if it is', 'at that time', 'by', 'if', 'for that reason', 'because of that', 'so as', 'if he is', 'after having', 'meanwhile',
               'subsequently', 'earlier', 'on the contrary', 'as a result', 'hence', 'regardless', 'in more detail', 'because', 'incidentally', 'as evidence',
               'generally', 'so', 'if it were', 'because of']
"""

class_label = ['Comparison', 'Contingency', 'Expansion', 'Temporal']

subtype_label = ['Comparison.Similarity', 'Comparison.Contrast', 'Comparison.Concession+SpeechAct.Arg2-as-denier+SpeechAct', 'Comparison.Concession.Arg2-as-denier', 'Comparison.Concession.Arg1-as-denier', 
                 'Contingency.Purpose.Arg2-as-goal', 'Contingency.Purpose.Arg1-as-goal', 'Contingency.Condition+SpeechAct', 'Contingency.Condition.Arg2-as-cond', 'Contingency.Condition.Arg1-as-cond', 'Contingency.Cause+SpeechAct.Result+SpeechAct', 'Contingency.Cause+SpeechAct.Reason+SpeechAct', 'Contingency.Cause+Belief.Result+Belief', 'Contingency.Cause+Belief.Reason+Belief', 'Contingency.Cause.Result', 'Contingency.Cause.Reason', 
                 'Expansion.Substitution.Arg2-as-subst', 'Expansion.Manner.Arg2-as-manner', 'Expansion.Manner.Arg1-as-manner', 'Expansion.Level-of-detail.Arg2-as-detail', 'Expansion.Level-of-detail.Arg1-as-detail', 'Expansion.Instantiation.Arg2-as-instance', 'Expansion.Instantiation.Arg1-as-instance', 'Expansion.Exception.Arg2-as-excpt', 'Expansion.Exception.Arg1-as-excpt', 'Expansion.Equivalence', 'Expansion.Disjunction', 'Expansion.Conjunction', 
                 'Temporal.Synchronous', 'Temporal.Asynchronous.Succession', 'Temporal.Asynchronous.Precedence']

subtype_label_word = ['similarly', 'but', 'but', 'however', 'although',
                      'for', 'for', 'if', 'if', 'if', 'because', 'so', 'because', 'so', 'because', 'so', 
                      'instead', 'by', 'thereby', 'specifically', 'specifically', 'specifically', 'specifically', 'and', 'and', 'and', 'and', 'and',
                      'simultaneously', 'previously', 'then']


ans_word={'although':0,'nevertheless':1,'but':2,'however':3,'because':4,'as':5,'so':6,'consequently':7,'thus':8,'since':9,
          'instead':10,'rather':11,'or':12,'and':13,'also':14,'furthermore':15,'instance':16,'example':17,'first':18,
          'indeed':19,'specifically':20,'then':21,'subsequently':22,'previously':23,'earlier':24,'after':25,
          'meanwhile':26}

dashscope.api_key='sk-cfbabcef788949dfb793bfa6fac472d0'
f=open('threshhold_test/interaction_llm_adjust0.75_3.txt','a',encoding='utf-8')
threshhold=[0,0.6,0.6,0.7,0.8,0.8,0.7]
def prepro_data_train(train_file_list):

    train_label = []
    train_arg_1 = []
    train_arg_2 = []
    train_label_list = []
    train_label_conn=[]
    comparison=[]
    contingency=[]
    expansion=[]
    temporal=[]

    for line in train_file_list:
        sentence=line.split('||')
        train_arg_1.append(sentence[1])
        train_arg_2.append(sentence[2])
        train_label.append(eval(sentence[0])[0])
        train_label_conn.append(ans_word[eval(sentence[0])[2]])
        comparison.append(sentence[3])
        contingency.append(sentence[4])
        expansion.append(sentence[5])
        temporal.append(sentence[6])

    for cla in train_label:
        if cla == class_label[0]:
            train_label_list.append([1, 0, 0, 0])
        elif cla == class_label[1]:
            train_label_list.append([0, 1, 0, 0])
        elif cla == class_label[2]:
            train_label_list.append([0, 0, 1, 0])
        elif cla == class_label[3]:
            train_label_list.append([0, 0, 0, 1])
        else:
            print('error')

    return train_arg_1, train_arg_2, train_label_list,train_label_conn,comparison,contingency,expansion,temporal

def prepro_data_dev(dev_file_list):

    dev_label = []
    dev_arg_1 = []
    dev_arg_2 = []
    dev_label_list = []
    dev_label_conn=[]
    comparison = []
    contingency = []
    expansion = []
    temporal = []

    for line in dev_file_list:
        sentence=line.split('||')
        dev_arg_1.append(sentence[1])
        dev_arg_2.append(sentence[2])
        dev_label.append(eval(sentence[0])[0])
        dev_label_conn.append(ans_word[eval(sentence[0])[2]])
        comparison.append(sentence[3])
        contingency.append(sentence[4])
        expansion.append(sentence[5])
        temporal.append(sentence[6])

    for cla in dev_label:
        if cla == class_label[0]:
            dev_label_list.append([1, 0, 0, 0])
        elif cla == class_label[1]:
            dev_label_list.append([0, 1, 0, 0])
        elif cla == class_label[2]:
            dev_label_list.append([0, 0, 1, 0])
        elif cla == class_label[3]:
            dev_label_list.append([0, 0, 0, 1])
        else:
            print('error')

    return dev_arg_1, dev_arg_2, dev_label_list,dev_label_conn,comparison,contingency,expansion,temporal

def prepro_data_test(test_file_list):

    test_label = []
    test_arg_1 = []
    test_arg_2 = []
    test_label_list = []
    test_label_conn=[]
    comparison = []
    contingency = []
    expansion = []
    temporal = []

    for line in test_file_list:
        sentence=line.split('||')
        test_arg_1.append(sentence[1])
        test_arg_2.append(sentence[2])
        test_label.append(eval(sentence[0])[0])
        # test_label.append(sentence[0].strip())
        test_label_conn.append(ans_word[eval(sentence[0])[2]])
        comparison.append(sentence[3])
        contingency.append(sentence[4])
        expansion.append(sentence[5])
        temporal.append(sentence[6])

    for cla in test_label:
        if cla == class_label[0]:
            test_label_list.append([1, 0, 0, 0])
        elif cla == class_label[1]:
            test_label_list.append([0, 1, 0, 0])
        elif cla == class_label[2]:
            test_label_list.append([0, 0, 1, 0])
        elif cla == class_label[3]:
            test_label_list.append([0, 0, 0, 1])
        else:
            print('error')

    return test_arg_1, test_arg_2, test_label_list,test_label_conn,comparison,contingency,expansion,temporal

def attribute_label_prediction(net, input_embeds, mask_arg, token_mask_indices, Token_id, tokenizer, batch_arg,f,ref_index):

    input_embeds.requires_grad_()

    def forward_label_predict(input_embeds):
        out = net.RoBERTa_MLM.roberta(inputs_embeds=input_embeds, attention_mask=mask_arg)[0]
        logits = net.RoBERTa_MLM.lm_head(out)
        mask_logits = torch.stack([logits[i][token_mask_indices[i]] for i in range(len(token_mask_indices))])
        selected = mask_logits[:, Token_id]  # shape: (B, 27)
        pred_indices = torch.argmax(selected, dim=1)
        pred_scores = selected[torch.arange(len(pred_indices)), pred_indices]
        return pred_scores

    ig1 = IntegratedGradients(forward_label_predict)
    attributions1, delta1 = ig1.attribute(input_embeds,
                                          baselines=torch.zeros_like(input_embeds),
                                          return_convergence_delta=True,
                                          internal_batch_size=input_embeds.shape[0])




    # 可视化前2个样本
    for i in range(len(batch_arg)):
        tokens = tokenizer.convert_ids_to_tokens(batch_arg[i])
        scores = attributions1[i].sum(dim=-1).detach().cpu().numpy()
        # print(f"\n[归因] 样本 {i+1} 标签预测输入的重要性：")
        # print(" ".join([f"{tok}({score:.2f})" for tok, score in zip(tokens, scores)]))
        s=" ".join([f"{tok}({score:.2f})" for tok, score in zip(tokens, scores)])
        f.write(str(ref_index[i].tolist())+'||'+ s+'\n')
        # print(s)

    return attributions1

def delete_exp_by_keyword_bounds(
        input_ids,
        attention_mask,
        label_batch,
        bounds_batch
):
    """
    将每条样本中概率最低的 num_to_mask 个段落，在 attention_mask 中置为 0（屏蔽注意力），不改动 input_ids。
    """
    B, L = attention_mask.shape
    device = attention_mask.device

    for b in range(B):
        input=input_ids[b]
        mask = attention_mask[b]
        bounds = bounds_batch[b]
        label_index=max(label_batch[b])
        N = len(bounds)

        if N < 5:
            continue

        #         if N == 0 or probs.numel() != N:
        #             continue
        s=bounds[label_index]
        e = bounds[label_index + 1] - 1
        input[s:e+1]=0
        mask[s:e + 1] = 0
        # 选出概率最低的若干段索引，降序处理
        #
        # for k in rm_idx:
        #     s=bounds[k]
        #     e=bounds[k+1]-1
        #     # s, e = bounds[k]
        #     if e >= s and 0 <= s < L and 0 <= e < L:
        #         mask[s:e + 1] = 0  # 将 attention_mask 的该段设为 0

    return input_ids,attention_mask


def gettext(role,content):
    text=[{"role": "system", "content": "You are an expert in discourse relation analysis."}]
    jsoncon={}
    jsoncon["role"]=role
    jsoncon["content"]=content
    text.append(jsoncon)
    return text

def llm_generation(arg1,arg2,class1,class2,exp1,exp2):
    prompt_template = Template("""
    Below is an implicit discourse relation sample:
    Arg1: $arg1
    Arg2: $arg2
    The two potential relation categories are: $class1 and $class2.
    Your task: Generate only the instance-specific discrimination rules for distinguishing $class1 and $class2.  
    Follow all requirements below:
    [STRICT REQUIREMENTS]

    1. Output exactly 2 rules.

    2. Each rule must explicitly differentiate two relation categories based on this specific instance (no generic category definitions).

    3. Do NOT output explanations, introductions, conclusions, or any extra text.

    4. The output MUST strictly follow format below, with no additional characters:

    rules:  1...  2... 
    """)
    prompt = prompt_template.substitute(

        arg1=arg1,

        arg2=arg2,

        class1=class1,

        class2=class2

    )
    question = gettext('user', prompt)
    response = dashscope.Generation.call(model='qwen-long', messages=question, temperature=0)
    if response["output"] is None:
        response = dashscope.Generation.call(model='qwen-long', messages=question)
        if response["output"] is None:
            return None
    rules=response["output"]["choices"][0]["message"]["content"]
    # input_new='Arg1:' + arg1 + ' ' + 'Arg2:' + arg2 +' The conjunction between Arg1 and Arg2 is <mask> ,so which of the following options represents the relationship between Arg1 and Arg2 ? A. Comparison B. Contingency C. Expansion D. Temporal' + 'Reference explanation: </s> 1.' +\
    # exp1 + ' </s> 2.' + exp2 + ' '+rules
    return rules

def interaction_llm(arg,attention,rel_probs,conn_probs, tokenizer,text_origin,ref_indices,epoch,rel_probs0,conn_probs0,batch_indices):
    # rule_vector_arg = torch.zeros(len(arg),512)
    # rule_vector_attention=torch.zeros(len(arg),512)
    rule_vectors_arg=[]
    rule_vectors_attention=[]
    process_mask=[]
    mask_indice_new=[]

    for i in range(len(arg)):
        if max(rel_probs[i])<threshhold[epoch]:
            rm_idx = torch.sort(torch.topk(rel_probs[i], k=2, largest=True).indices).values.tolist()
            confusion_class1=class_label[rm_idx[0]]
            confusion_class2=class_label[rm_idx[1]]
            arg1=text_origin[i].split('||')[0]
            arg2=text_origin[i].split('||')[1]
            exp1=text_origin[i].split('||')[rm_idx[0]+2]
            exp2=text_origin[i].split('||')[rm_idx[1]+2]
            rules=llm_generation(arg1,arg2,confusion_class1,confusion_class2,exp1,exp2)
# t = tensor.detach().cpu()
# print(["{:.4f}".format(x) for x in t.tolist()])
            # original_text=tokenizer.decode(arg_new[i],skip_special_tokens=True)
            if rules is not None:
                process_mask.append(True)
                new_text='Arg1:' + arg1 + ' ' + 'Arg2:' + arg2 +'The conjunction between Arg1 and Arg2 is <mask> ,so which of the following options represents the relationship between Arg1 and Arg2 ? A. Comparison B. Contingency C. Expansion D. Temporal' + 'The two confusing relationship categories are '+confusion_class1+' and '+confusion_class2+' .The' \
                  'determination rules for these two relationship are as follows: '+rules
                # new_text = ' Arg1: '+arg1+' Arg2: '+arg2 + ' rules: ' + rules
                # t=rel_probs[i].detach().cpu()
                # t1=conn_probs[i].detach().cpu()
                # t2 = rel_probs0[i].detach().cpu()
                # t3 = conn_probs0[i].detach().cpu()
                # f.write(str(epoch)+'||'+str(["{:.4f}".format(x) for x in t.tolist()])+'||'+str(["{:.4f}".format(x) for x in t1.tolist()])+'||'+arg1+'||'+arg2+'||'+rules+'\n')
                # f.write(str(batch_indices[i]) + '||' + str(["{:.4f}".format(x) for x in t2.tolist()]) + '||' + str(
                #     ["{:.4f}".format(x) for x in t3.tolist()])+ '||' + str(["{:.4f}".format(x) for x in t.tolist()]) + '||' + str(
                #     ["{:.4f}".format(x) for x in t1.tolist()]) + '||' + arg1 + '||' + arg2 + '||' +rules +'\n')

                encode_dict = tokenizer.encode_plus(
                    new_text,
                    add_special_tokens=True,
                    padding='max_length',
                    max_length=512,
                    truncation=True,
                    pad_to_max_length=True,
                    return_attention_mask=True,
                    return_tensors='pt')
                rule_vectors_arg.append(encode_dict['input_ids'].cuda())
                rule_vectors_attention.append(encode_dict['attention_mask'].cuda())
                try:
                    mask_indice_new.append(
                        np.argwhere(np.array(encode_dict['input_ids']) == 50264)[0][1])  # id of <mask> is 50264
                except IndexError:
                    print(encode_dict['input_ids'])
                    print(np.argwhere(np.array(encode_dict['input_ids']) == 50264))
            else:
                process_mask.append(False)
                rule_vectors_arg.append(torch.zeros(1, 512).cuda())
                rule_vectors_attention.append(torch.zeros(1,512).cuda())
                mask_indice_new.append(0)
        else:
            process_mask.append(False)
            rule_vectors_arg.append(torch.zeros(1, 512).cuda())
            rule_vectors_attention.append(torch.zeros(1, 512).cuda())
            mask_indice_new.append(0)

    rule_vector_arg = torch.cat(rule_vectors_arg, dim=0)  # 形状: (batch_size, 512)
    rule_vector_attention = torch.cat(rule_vectors_attention, dim=0)
    return rule_vector_arg,rule_vector_attention,process_mask,mask_indice_new