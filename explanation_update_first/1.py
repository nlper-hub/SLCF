f1=open('explanation_update_first/test_new_updated_first1.txt','w',encoding='utf-8')
with open('explanation_update_first/test_new_updated_first.txt','r',encoding='utf-8') as f:
    lines=f.readlines()
    lines=[line.strip() for line in lines]
    for line in lines:
        sentence=line.split('||')
        s=sentence[0]+'|| '+sentence[1].strip()+' || '+sentence[2].strip()+'||'+sentence[3].strip()+'||'+sentence[4].strip()+'||'+sentence[5].strip()+'||'+sentence[6].strip()+'\n'
        f1.write(s)
f1.close()