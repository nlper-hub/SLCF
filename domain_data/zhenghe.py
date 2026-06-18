f1=open('domain_data/WK/comparison.txt','r',encoding='utf-8').readlines()
line_comparison=[line.strip() for line in f1]
f2=open('domain_data/WK/contingency.txt','r',encoding='utf-8').readlines()
line_contingency=[line.strip() for line in f2]
f3=open('domain_data/WK/expansion.txt','r',encoding='utf-8').readlines()
line_expansion=[line.strip() for line in f3]
f4=open('domain_data/WK/temporal.txt','r',encoding='utf-8').readlines()
line_temporal=[line.strip() for line in f4]
# f5=open('result_analysis/explanation_update.txt','r',encoding='utf-8').readlines()
# line_origin=[line.strip() for line in f5]

f=open('domain_data/WK_explanation.txt','w',encoding='utf-8')
for i in range(len(line_comparison)):
    label=line_comparison[i].split('||')[0]
    arg1=line_comparison[i].split('||')[1]
    arg2=line_comparison[i].split('||')[2]
    comparison=line_comparison[i].split('||')[3]
    contingency=line_contingency[i].split('||')[3]
    expansion=line_expansion[i].split('||')[3]
    temporal=line_temporal[i].split('||')[3]
    s=label+' || '+arg1.strip()+' || '+arg2.strip()+'||'+comparison.strip()+'||'+contingency.strip()+'||'+expansion.strip()+'||'+temporal.strip()+'\n'
    f.write(s)
f.close()
