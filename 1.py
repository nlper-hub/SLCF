# def llm_generation(arg1,arg2,class1,class2,exp1,exp2):
#     prompt_template = Template("""
#     Below is an implicit discourse relation sample:
#     Arg1: $arg1
#     Arg2: $arg2
#     The two potential relation categories are: $class1 and $class2.
#     Your task: Generate only the instance-specific discrimination rules for distinguishing $class1 and $class2.
#     Follow all requirements below:
#     [STRICT REQUIREMENTS]
#
#     1. Output exactly 2 rules.
#
#     2. Each rule must explicitly differentiate two relation categories based on this specific instance (no generic category definitions).
#
#     3. Do NOT output explanations, introductions, conclusions, or any extra text.
#
#     4. The output MUST strictly follow format below, with no additional characters:
#
#     rules:  1...  2...
#     """)
#     prompt = prompt_template.substitute(
#
#         arg1=arg1,
#
#         arg2=arg2,
#
#         class1=class1,

#         class2=class2
#
#     )
#     question = gettext('user', prompt)
#     response = dashscope.Generation.call(model='qwen-long', messages=question, temperature=0.1)
#     if response["output"] is None:
#         response = dashscope.Generation.call(model='qwen-long', messages=question)
#         if response["output"] is None:
#             return None
#     rules=response["output"]["choices"][0]["message"]["content"]
#     # input_new='Arg1:' + arg1 + ' ' + 'Arg2:' + arg2 +' The conjunction between Arg1 and Arg2 is <mask> ,so which of the following options represents the relationship between Arg1 and Arg2 ? A. Comparison B. Contingency C. Expansion D. Temporal' + 'Reference explanation: </s> 1.' +\
#     # exp1 + ' </s> 2.' + exp2 + ' '+rules
#     return rules

import dashscope
from string import Template
dashscope.api_key='sk-cfbabcef788949dfb793bfa6fac472d0'
question = [{"role":"system","content":"你是一个有帮助的助手，随时准备协助用户处理各种任务与问题。"},
            {"role":"user","content":"请介绍以下什么是认知计算"}]
response = dashscope.Generation.call(model='qwen-long', messages=question,temperature=0,seed=42)
rules=response["output"]["choices"][0]["message"]["content"]
print(rules)
