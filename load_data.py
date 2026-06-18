# -*- coding: utf-8 -*-

def load_data():
    # text
    train_data = []
    dev_data = []
    test_data = []
    with open('pdtb_explanation/train_new.txt','r',encoding='utf-8') as ftrain:
        lines=ftrain.readlines()
        lines=[line.strip() for line in lines]
        for line in lines:
            train_data.append(line)
    with open('pdtb_explanation/dev_new.txt','r',encoding='utf-8') as fdev:
        lines=fdev.readlines()
        lines=[line.strip() for line in lines]
        for line in lines:
            dev_data.append(line)
    with open('pdtb_explanation/test_new.txt','r',encoding='utf-8') as ftest:#74.38 69.01
        lines=ftest.readlines()
        lines=[line.strip() for line in lines]
        for line in lines:
            test_data.append(line)
    # with open('domain_data/EP_explanation.txt','r',encoding='utf-8') as ftest:#74.38 69.01
    #     lines=ftest.readlines()
    #     lines=[line.strip() for line in lines]
    #     for line in lines:
    #         test_data.append(line)

    return train_data, dev_data, test_data

    # with open('explanation_update_first/test_new_updated1.txt','r',encoding='utf-8') as ftest:#74.86 70.60
    #     lines=ftest.readlines()
    #     lines=[line.strip() for line in lines]
    #     for line in lines:
    #         test_data.append(line)
    # with open('explanation_update_first/test_new_updated1.txt','r',encoding='utf-8') as ftest:#75.05 70.68
    #     lines=ftest.readlines()
    #     lines=[line.strip() for line in lines]
    #     for line in lines:
    #         test_data.append(line)
'''
下面是一个隐式篇章关系识别任务的样本：
Arg1:ABC Sports was looking for ways to lift deflated halftime ratings for `` Monday Night Football .
Arg2:that now `` tens of thousands '' of fans call its 900 number each week to vote for the best punt return , quarterback sack , etc
这两句话存在两个高度混淆的关系类别：Contingency 和 Expansion
请不要直接给出最终类别，只需给出：
1.这两个类别在该样本下的关键区分点
2.在该样本中，分别有哪些证据支持 ，有哪些证据支持
'''
'''
下面是一个隐式篇章关系识别任务的样本：
Arg1:ABC Sports was looking for ways to lift deflated halftime ratings for `` Monday Night Football .
Arg2:that now `` tens of thousands '' of fans call its 900 number each week to vote for the best punt return , quarterback sack , etc
请根据Arg1和Arg2的内容，生成区分二者关系为Contingency与Expansion的3-5条判别规则，这些规则必须是与本样本相关的语义特征，而不是概念性定义
'''
'''
Below is a sample for an implict discourse relation recognition task:
Arg1:ABC Sports was looking for ways to lift deflated halftime ratings for `` Monday Night Football .
Arg2:that now `` tens of thousands '' of fans call its 900 number each week to vote for the best punt return , quarterback sack , etc
Based on the content of Arg1 and Arg2, generate three discriminative rules to distinguish between the ralations of Contingency and Expansion. These rules must be semantically relevant features of the sample, not conceptual definitions.
'''