import json
import numpy as np
import pandas as pd
import os.path
import os

def data_collect(dirr,task,files):
    testdict={}
    n=0
    for item in files:
        jsonfile=dirr+'/'+task+'/'+item
        if os.path.isfile(jsonfile):
            json_data=open(jsonfile).read().split('\n')
            for i in range(len(json_data)):
                if json_data[i] != '':
                    testdict.update({n:json.loads(json_data[i])})
                    n=n+1
        else:
            print(jsonfile+' not found!')

    return(testdict)
    
def countbins(testdict,intervals,acc):
    #print(intervals)
    labeldict={}
    numdict={}
    for j in acc:
        i=testdict[j]['label']

        for x in range(len(intervals)):
            if intervals[x][0] <=  i < intervals[x][1]:
                p=x
            
                if p not in labeldict.keys():
                    labeldict.update({p:[]})
                    numdict.update({p:{'class':p,
                                        'num':0,
                                      'min':intervals[x][0],
                                      'max':intervals[x][1]}})

                labeldict[p].append(j)
                numdict[p]['num']= numdict[p]['num']+1
        
    return pd.DataFrame(numdict).T,labeldict


def countlabels(testdict):
    numdict={}
    alllabel=[testdict[x]['label'] for x in testdict.keys()]
    for i in alllabel:
        if i in numdict.keys():
            numdict[i]=numdict[i]+1
        else:
            numdict.update({i:1})
        
    return [(x,numdict[x]) for x in set(list(numdict.keys()))]


def countl(testdict,alllabel):
    labeldict={}
    numdict={}
    for j in testdict.keys():
        i=testdict[j]['label']
        if i not in numdict.keys():
            numdict.update({i:{'class':i,
                             'num':0}})
            labeldict.update({i:[]})

        numdict[i]['num']= numdict[i]['num']+1
        labeldict[i].append(j)
        
    return pd.DataFrame(numdict).T,labeldict

def onedim_allocate(clnums,cls,labeldict,datarange,myround=10):
    allrec=[]
    avg=int(datarange/len(cls))
    sucessnum=0
    for l in range(myround):
        print('round'+str(l))
        if len(allrec) >= datarange:
            break
 
        for i in range(len(cls)):
            if clnums[i] < avg:
                for j in labeldict[cls[i]]:
                    if j not in allrec:
                        allrec.append(j)

            else:
                recnum=0
                for j in labeldict[cls[i]]:
                    if j not in allrec:
                        allrec.append(j)
                        recnum=recnum+1
                    if recnum >= avg or len(allrec) >= datarange:
                        break

            sucessnum=sucessnum+1
            if sucessnum >= len(cls):
                break
            else:
                avg=int((datarange-len(allrec))/(len(cls)-sucessnum))
     
    return allrec


def count_multilabels(testdict,acc,task,intervals=[]):

    labeldict={}
    numstack=len(testdict[list(testdict.keys())[0]]['label'])

    for i in range(numstack):
        labeldict[i]={}
        #print('round'+str(i))

        if task == 'multidim_classification':
            for j in acc:
                p=testdict[j]['label'][i]
                if p not in labeldict[i].keys():
                    labeldict[i][p]=[]

                labeldict[i][p].append(j)

        if task == 'multidim_regression':
            for j in acc:
                for x in range(len(intervals[i])):
                    if intervals[i][x][0] <=  testdict[j]['label'][i] < intervals[i][x][1]:
                        p=x
                        break
                    
                if p not in labeldict[i].keys():
                        labeldict[i][p]=[]

                labeldict[i][p].append(j)

    locdict={}
    num=0
    for k in labeldict.keys():
        for x in labeldict[k].keys():
            locdict[num]={'k':k,'x':x,'number':len(labeldict[k][x])}
            num=num+1

    df=pd.DataFrame(locdict).T
    
    return df,labeldict


def multidim_allocate(orderedk,orderedx,labeldict,datarange,myround):
    allrec=[]
    avg=int(datarange/len(orderedk))
    sucessnum=0

    for l in range(myround):
        print('round'+str(l))
        if len(allrec) >= datarange:
            break
        
        for i in range(len(orderedk)):
        #print(len(labeldict[orderedk[i]][orderedx[i]]))

            if len(labeldict[orderedk[i]][orderedx[i]]) < avg:
                for j in labeldict[orderedk[i]][orderedx[i]]:
                    if j not in allrec:
                        allrec.append(j)
            else:
                recnum=0
                for j in labeldict[orderedk[i]][orderedx[i]]:
                    if j not in allrec:
                        allrec.append(j)
                        recnum=recnum+1
                    if recnum >= avg  or len(allrec) >= datarange:
                        break

            sucessnum=sucessnum+1
            if sucessnum >= len(orderedk):
                break
            else:
                avg=int((datarange-len(allrec))/(len(orderedk)-sucessnum))

    return allrec


class DataPrepare:
    def __init__(self, task:str, data_dir:str,labeltype:str, datarange:int, ratio={'train':0.8,'test':0.1,'eval':0.1},files=['eval.jsonl', 'test.jsonl','train.jsonl'], num_bins=5):
        self.task = task
        self.data_dir = data_dir
        self.datarange=datarange
        self.labeltype=labeltype
        self.bins=num_bins
        self.files=files
        self.ratio=ratio
        
    def dataload(self):
        self.testdict=data_collect(self.data_dir,self.task,self.files)
        self.orig_size=len(self.testdict)
        self.acc=[int(x) for x in np.random.permutation(self.orig_size)]
        
        print('Total number of datapoints in task '+self.task+' '+str(self.orig_size))
        if self.orig_size < self.datarange:
            print('The size of the original dataset is larger than the value to decrease to, so the output dataset size will remain its original size')
            self.datarange=self.orig_size

        self.setnum={x:int(self.ratio[x]*self.datarange) for x in self.ratio.keys()}
        print('The output dataset will be partioned as: ')
        print(self.setnum)

    def prepare(self):
        if self.labeltype not in ['onedim_regression','onedim_classification','multidim_regression','multidim_classification']:
            print(self.labeltype+' is not a valid labeltype input for DataPrepare!')
        
        else:
            if self.labeltype=='onedim_classification':
                df,labeldict=countl(self.testdict,self.acc)
                
                cls=list(df.sort_values('num')['class'])
                clnums=list(df.sort_values('num')['num'])

                self.allrec=onedim_allocate(clnums=clnums,cls=cls,labeldict=labeldict,datarange=self.datarange,myround=10)
                print(str(len(self.allrec)) + ' datapoints allocated.')

            if self.labeltype=='onedim_regression':
                maxv=max([self.testdict[x]['label'] for x in self.testdict.keys()])+0.0001
                minv=min([self.testdict[x]['label'] for x in self.testdict.keys()])
                self.intervals=[[minv+(maxv-minv)/self.bins*x,minv+(maxv-minv)/self.bins*(x+1)] for x in range(self.bins)]

                df,labeldict=countbins(self.testdict,self.intervals,self.acc)
                cls=list(df.sort_values('num')['class'])
                clnums=list(df.sort_values('num')['num'])
                
                self.allrec=onedim_allocate(clnums=clnums,cls=cls,labeldict=labeldict,datarange=self.datarange,myround=10)
                print(str(len(self.allrec)) + ' datapoints allocated.')

            if self.labeltype=='multidim_classification':
                df,labeldict=count_multilabels(self.testdict,self.acc,self.labeltype)
                orderedk=list(df.sort_values('number')['k'])
                orderedx=list(df.sort_values('number')['x'])
                self.allrec=multidim_allocate(orderedk=orderedk,
                                              orderedx=orderedx,
                                              labeldict=labeldict,
                                              datarange=self.datarange,myround=20)
                print(str(len(self.allrec)) + ' datapoints allocated.')


            if self.labeltype=='multidim_regression':
                numstack=len(self.testdict[list(self.testdict.keys())[0]]['label'])
                
                intervals=[]
                for i in range(numstack):
                    vals=[self.testdict[x]['label'][i] for x in self.testdict.keys()]
                    maxv=max(vals)+0.0001
                    minv=min(vals)
                    intervals.append([[minv+(maxv-minv)/self.bins*x,minv+(maxv-minv)/self.bins*(x+1)] for x in range(self.bins)])

                self.intervals=intervals
                #print('Dataset intervals:')
                #print(intervals)
                
                df,labeldict=count_multilabels(self.testdict,self.acc,self.labeltype,self.intervals)
                orderedk=list(df.sort_values('number')['k'])
                orderedx=list(df.sort_values('number')['x'])
                self.allrec=multidim_allocate(orderedk=orderedk,
                                              orderedx=orderedx,
                                              labeldict=labeldict,
                                              datarange=self.datarange,myround=20)
                print(str(len(self.allrec)) + ' datapoints allocated.')
                
    
            randorder=[int(x) for x in np.random.permutation(len(self.allrec))]

            recnum=0
            self.dataset={}
            for i in self.ratio.keys():
                self.dataset[i]={}
                for j in randorder[recnum:(int(self.ratio[i]*self.datarange)+recnum)]:
                    k=self.allrec[j]
                    self.dataset[i].update({k:self.testdict[k]})

                recnum=int(self.ratio[i]*self.datarange)+recnum

            print('Orignal dataset distribution:')
            return df

    def write_to(self,outdir=os.getcwd(),newtask=''):
        try: 
            self.dataset
        except NameError:
            print('Please do .prepare() before output results')
        else:
            self.outdir=outdir
            if newtask == '':
                self.newtask=self.task
            else:
                self.newtask=newtask
            
            out_path=self.outdir+'/'+self.newtask
            if not os.path.isdir(out_path):
                os.mkdir(out_path)
            
            for k in self.ratio.keys():
                with open(out_path+'/'+k+'.jsonl', 'w') as f:
                    for i in self.dataset[k].keys():
                        json.dump(self.dataset[k][i],f)
                        f.write('\n')

    def distribution(self):
        try: 
            self.dataset
        except NameError:
            print('Please do .prepare() before perform distribution analysis on the new dataset')
        else: 
            newdict={}
            for i in self.allrec:
                newdict.update({i:self.testdict[i]})
                
            if self.labeltype=='onedim_classification':
                df,labeldict=countl(newdict,self.allrec)
                print('New dataset distribution:')
                return df

            if self.labeltype=='onedim_regression':
                df,labeldict=countbins(newdict,self.intervals,self.allrec)
                print('New dataset distribution:')
                return df

            if self.labeltype=='multidim_classification':
                df,labeldict=count_multilabels(newdict,self.allrec,self.labeltype)
                print('New dataset distribution:')
                return df

            if self.labeltype=='multidim_regression':
                df,labeldict=count_multilabels(newdict,self.allrec,self.labeltype,self.intervals)
                print('New dataset distribution:')
                return df

    def summarise(self):
        try: 
            self.dataset
        except NameError:
            print('Please do .prepare() before summarise on results')
        else:
            print('data_split: '+ str([x for x in self.ratio]))
            print('sample_num: '+ str(len(self.allrec)))
            if 'sequence' in self.testdict[0]:
                vals=[]
                for i in self.dataset.keys():
                    vals=vals+[len(self.dataset[i][x]['sequence']) for x in self.dataset[i].keys()]

                print('min_length: '+ str(min(vals)))
                print('max_length: '+ str(max(vals)))
            
            print('dataset_ratio: '+ str([self.ratio[x] for x in self.ratio]))

            if self.labeltype=='onedim_classification':
                for i in self.dataset.keys():
                    lb=countlabels(self.dataset[i])
                    print('label_'+i+'_counter: ',str(lb))
            