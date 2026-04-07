# textproj

`textproj` is a Python package for projecting text onto theory-driven semantic axes.


## Installation

Python 3.10 or later is recommended.

```bash
pip install textproj-1.0.0-py3-none-any.whl
```

Dependencies include:

```
pip install cntext
```

<br>


## Example Usage

In this example, the Goal Specificity construct is defined using two anchor-word sets, and WEPA is then used to measure the level of goal specificity reflected in the user's text.

```python
from textproj import wepa
import cntext as ct


# Load the embedding model
M1 = ct.load_w2v('corpus-GloVe.200.15.bin')

# Positive anchor words for Goal Specificity
GoalSpecificityPOSs = ["体重", "kg", "公斤", "体脂率", "bmi", "配速", "公里", "km", "时长", 
        "小时", "分钟", "热量", "卡路里", "大卡", "围度", "次数", "组数", "rm", "心率", "步数"]
# Negative anchor words for Goal Specificity
GoalSpecificityNEGs = ["差不多", "大概", "变瘦", "变强", "变好", "变美", "变帅", "进步", "坚持", 
        "状态", "感觉", "精神", "健康点", "轻盈", "有型", "好看"]


    
# Example texts with different levels of Goal Specificity
      
TEXTs = ["完成了3组卧推，每组10次，重量80kg。",          #Highest Goal Specificity Level
         #Completed 3 sets of bench press, 10 reps per set, at 80 kg.
         
         "今天跑步5公里，用了30分钟，消耗了400卡路里。",   #High Goal Specificity Level
         #Ran 5 kilometers today in 30 minutes and burned 400 calories.
         
         "差不多就行了，今天有点累。",                   #Low Goal Specificity Level
         #Close enough is fine. Feeling a bit tired today.
        
         "希望自己能变得更强。"]                        #Lowest Goal Specificity Level   
         #I hope I can become stronger.              
         


print("Goal Specificity Score: \n")
for text in TEXTs:
    proj_score = wepa(model=M1, 
                      text=text, 
                      poswords=GoalSpecificityPOSs, 
                      negwords=GoalSpecificityNEGs
                     )
    print(f'{proj_score:.2f}', text)
```
Run
```
Loading corpus-GloVe.200.15.bin...
Goal Specificity Score: 

1.25 完成了3组卧推，每组10次，重量80kg。       #Completed 3 sets of bench press, 10 reps per set, at 80 kg.
0.98 今天跑步5公里，用了30分钟，消耗了400卡路里。#Ran 5 kilometers today in 30 minutes and burned 400 calories.
-0.15 差不多就行了，今天有点累。               #Close enough is fine. Feeling a bit tired today.
-1.39 希望自己能变得更强。                    #I hope I can become stronger.       
```

<br>

## Repository Contents
- wepa/                            package source code
- AnchorWords/                     anchor-word dictionaries
- quickstact.ipynb                 example usage notebook
- corpus-GloVe.200.15.bin          GloVe embedding model
- textproj-1.0.0-py3-none-any.whl  built wheel package for local installation